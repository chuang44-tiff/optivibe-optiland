"""Design tools for the Optiland MCP server.

``DesignSession`` extends ``LensSession`` with tools that build and edit lenses
and, in :mod:`optivibe_optiland.assess`, tools that verify, measure and grade
them. Every tool runs alone under the session's one re-entrant lock, on the
NumPy backend, with anything it prints sent to stderr; the caller's backend is
put back afterwards. This module does not need the ``mcp`` package.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import errno
import functools
import hashlib
import importlib.util
import inspect
import json
import math
import numbers
import os
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import optiland.backend as be
from optiland import fileio, operand_registry, samples
from optiland.fileio import (
    load_optiland_file,
    save_obj_to_json,
    save_optiland_file,
)
from optiland.fileio.optiland_handler import OptilandEncoder
from optiland.geometries import EvenAsphere, Plane, StandardGeometry
from optiland.materials import (
    GlassTable,
    IdealMaterial,
    MatchPolicy,
    Material,
    MaterialRegistry,
)
from optiland.materials.agf import agf_search_dirs, find_agf_catalog, read_agf
from optiland.mcp.tools import LensSession
from optiland.multiconfig import MultiConfiguration
from optiland.optic import Optic
from optiland.optimization import CancelToken, ConfigurationError, OptimizationProblem
from optiland.optimization.evaluators import FiniteDiffEvaluator
from optiland.optimization.failure import check_initial_point
from optiland.optimization.operand.operand import METRIC_DICT
from optiland.paraxial_path import UnsupportedParaxialGeometryError
from optiland.surfaces.factories.geometry_configs import descriptor_for_type
from optiland.tolerancing import tolerance_registry
from optiland.tolerancing.presets import SCOPES as _TABLE_SCOPES

from optivibe_optiland import assess, glasses
from optivibe_optiland._compat import did_you_mean, json_restore, json_safe
from optivibe_optiland.design import links, numpy_backend, thermal, tolerance
from optivibe_optiland.design import verify as design_verify
from optivibe_optiland.design.criteria import RimRangeError, parse_rim
from optivibe_optiland.design.fold import FOLD_FIX, fold_note
from optivibe_optiland.design.glass_range import glass_range_warnings, holds
from optivibe_optiland.design.layout import (
    LayoutOptions,
    lens_digest,
    render_layout_png,
)
from optivibe_optiland.design.metrics import (
    MetricRefused,
    chief_ray_color_spread,
    working_fno,
)
from optivibe_optiland.design.optimize import (
    _SAME_COLOR_UM,
    CurvatureScaler,
    LateralColorBlock,
    OptimizeOutcome,
    _stop_frozen,
    merit_no_worse,
    optimize_and_verify,
    scale_by_effect,
)
from optivibe_optiland.design.vignetting import vignetting_warnings
from optivibe_optiland.design.zoom import (
    Zoom,
    ZoomFileError,
    ZoomGapError,
    apply_gaps,
    check_zoom,
    position_lens,
    position_numbers,
    read_zoom,
    zoom_table,
)
from optivibe_optiland.design.zoom import refresh_paraxial as _update_paraxial
from optivibe_optiland.multiconfig import ConfigurationTable
from optivibe_optiland.refusals import Refusal, refuse
from optivibe_optiland.watch import WatchLink

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from optiland.materials.base import BaseMaterial

# save_lens: file suffix -> (format name, name of the Optiland writer in
# optiland.fileio). None means the module-level save_optiland_file.
_SAVE_FORMATS: dict[str, tuple[str, str | None]] = {
    ".json": ("optiland-json", None),
    ".zmx": ("zemax", "save_zemax_file"),
    ".seq": ("codev", "save_codev_file"),
    ".len": ("oslo", "save_oslo_file"),
}
_SAVE_SUFFIXES = tuple(_SAVE_FORMATS)
_MAX_FIELDS = 12
_MAX_WAVELENGTHS = 7
_MAX_LISTED_SETS = 12
_MAX_BUILD_ROWS = 60
_INHERITED = ("describe_lens", "check_lens", "analyze")
_RAY_AIMING = ("paraxial", "iterative", "robust")
# The names Optiland's own factories accept, spelled as they spell them (the
# last is the legacy alias its factory maps to "imageFNO"). They are listed
# here so a misspelling is refused as a name, with the whole valid set, before
# Optiland is touched.
_APERTURE_TYPES = (
    "EPD",
    "imageFNO",
    "objectNA",
    "float_by_stop_size",
    "paraxialImageFNO",
)
_FIELD_TYPES = (
    "angle",
    "object_height",
    "paraxial_image_height",
    "real_image_height",
)
_ROW_KEYS = ("radius", "thickness", "material", "conic", "is_stop")
_REQUIRED_ROW_KEYS = ("radius", "thickness", "material")
_SYSTEM_REQUIRED = (
    "aperture_type",
    "aperture_value",
    "field_type",
    "fields",
    "wavelengths",
    "primary_index",
)
_SYSTEM_KEYS = (
    "aperture_type",
    "aperture_value",
    "field_type",
    "fields",
    "wavelengths",
    "primary_index",
    "field_weights",
    "wavelength_weights",
    "vignetting",
    "ray_aiming",
    "rim",
)
_STOP_ON_SURFACE_1_WARNING = (
    "design rule: never put the stop on surface 1 (the first surface after the "
    "object); move it deeper into the lens."
)
# The layout tool: the surface cap (60 build rows plus the object and image
# surfaces) and the listing caps and closed ranges of the arguments. The tool
# writes no file.
_MAX_LAYOUT_SURFACES = 62
_MAX_LAYOUT_FIELDS = 5
_MAX_LAYOUT_WAVELENGTHS = 3
_LAYOUT_RAYS_RANGE = (1, 11)
_LAYOUT_SIZE_RANGE = (600, 1600)

# The candidate store: the folder under the root, the two name grammars and the
# reserved stems, and the fixed shapes of a manifest, of a row and of the three
# records a row holds.
_STORE_DIR = "candidates"
# The kept optimizer runs: one lens file per run, numbered.
_TRAIL_DIR = "trail"
_TRAIL_NAME_RE = re.compile(r"([0-9]{3,})\.json", re.IGNORECASE)
_TRAIL_TRIES = 100
_NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_LABEL_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_SHA_RE = re.compile(r"[0-9a-f]{64}")
# A radius or thickness sent as text: a plain decimal number, and an "mm" after
# it that only the refusal reads.
_NUMBER_TEXT_RE = re.compile(
    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*(mm\s*)?",
    re.ASCII | re.IGNORECASE,
)
_RESERVED_STEMS = frozenset(
    ["con", "prn", "aux", "nul"]
    + [f"com{n}" for n in range(1, 10)]
    + [f"lpt{n}" for n in range(1, 10)]
)
_CAND_MANIFEST_KEYS = ("name", "rows")
_CAND_ROW_KEYS = (
    "seq",
    "label",
    "parent_seq",
    "sha256",
    "verify",
    "grade",
    "promoted",
)
_CAND_VERIFY_KEYS = ("verdict", "why")
_CAND_GRADE_KEYS = ("verdict", "why", "criteria_path", "criteria_sha256")
_CAND_PROMOTED_KEYS = ("forced", "reason")
# The remedies the store gives. Neither tool takes a path, so the only advice
# is to clear what stands in the server's own way.
_STORE_READ_FIX = "move the broken file aside; the other candidate files stay usable"

# merit_now of optimize: what its shares are of, and how many rows it tells
_MERIT_SHARE_OF = "your rows and the default merit, without floors"
_MERIT_ROWS = 40

# The optimization tool: the caps and closed sets of its arguments, the floor
# values, and the weight that makes a floor row outweigh the strongest quality
# row.
_MAX_OPT_VARIABLES = 60
_MAX_OPT_OPERANDS = 200
# The heaviest row optimize takes: the merit adds up (weight x error)^2.
_MAX_OPT_WEIGHT = 3.0
# Rows whose useful error is a small part of their unit; their weight is free.
_UNIT_ROWS = frozenset(
    {
        "lateral_color",
        "boresight_x",
        "boresight_y",
        "real_x_intercept",
        "real_y_intercept",
        "real_x_intercept_lcs",
        "real_y_intercept_lcs",
        "real_L",
        "real_M",
        "real_N",
        "mtf",
        "rms_spot_size",
        "rms_spot_all",
        "TSC",
        "TCC",
        "TAC",
        "TPC",
        "TAchC",
        "TchC",
        "TSC_sum",
        "TCC_sum",
        "TAC_sum",
        "TPC_sum",
        "TAchC_sum",
        "TchC_sum",
    }
)
# A radius variable on a surface this weak (|radius| in mm) or flat is refused;
# reciprocal_radius is the variable there: its value stays small.
_WEAKEST_RADIUS = 1e6
# The most rows the window's optimization panel takes, floor rows counted.
_MAX_SETUP_ROWS = 500
# A window reads an edge floor as broken when it is under it by more than this.
_FLOOR_SLACK_MM = 1e-9
# A spot row without a ray pattern gets this many uniform rays across the pupil.
_SPOT_RAYS = 12
# The operands taken in global x and y, refused on a folded lens.
_GLOBAL_AXIS_OPERANDS = frozenset(
    {
        "rms_spot_size",
        "rms_spot_all",
        "rms_wavefront",
        "rms_wavefront_all",
        "lateral_color",
    }
)
_MAX_ITER_RANGE = (1, 100000)
_MAX_SECONDS_RANGE = (1, 300)
_VARIABLE_TYPES = (
    "radius",
    "thickness",
    "conic",
    "asphere_coeff",
    "reciprocal_radius",
)
# set_asphere takes the r^4 to r^18 terms.
_MAX_ASPHERE_TERMS = 8
_VARIABLE_KEYS = ("type", "surface", "coeff", "min", "max")
_OPERAND_KEYS = ("name", "weight", "target", "min", "max")
_FLOOR_KEYS = (
    "min_center_glass",
    "min_edge_glass",
    "min_center_air",
    "min_edge_air",
)
# evaluate's and grade's names for the four floors, the same quantities in mm
_FLOOR_OTHER_NAMES = {
    "min_center_glass": "min_center_glass_mm",
    "min_edge_glass": "min_edge_glass_mm",
    "min_center_air": "min_center_air_mm",
    "min_edge_air": "min_edge_air_mm",
}
_FLOOR_WEIGHT_FACTOR = 100
# The capped floors of a single optimize with a default merit weigh the merit's
# own weight times this, by its kind; a wavefront merit is in waves and larger.
_CAPPED_WEIGHT_FACTORS = {"spot": 1, "wavefront": 10}
# Floors given with a default merit run in two stages: this share of the budget
# with that weight, the rest with _FLOOR_WEIGHT_FACTOR times it.
_LIGHT_SHARE = 0.7
# A second pass may leave a caller's floor short by up to this share of it, when its
# image is no worse; one more call brings the floor back.
_MOST_SHORT = 0.10
# The warnings of a run that are about its problem, not about the check of a lens.
_RUN_NOTES = ("stop_frozen:", "index_variable_replaces_glass:")
# A capped floor is this share of the lens's smallest value of its kind, not
# under this part of the full floor, and never above the full floor or the lens.
_CAP_SHARE = 0.8
_CAP_LEAST = 1 / 3
# The "default" floors: each center floor is the larger of its
# own minimum in mm and its share of |EFL|, and the glass edge floor that share
# of the glass centre floor.
_MIN_CENTER_AIR_FLOOR = 0.02
_CENTER_AIR_SHARE = 0.01
_MIN_CENTER_GLASS_FLOOR = 0.1
_CENTER_GLASS_SHARE = 0.03
_DEFAULT_EDGE_RATIO = 0.6
# Optiland calls a gap air when the index after its first surface is within
# 1e-2 of 1. Re-implemented here with the same tolerance because the test in
# ``optiland/optimization/constraint/physical.py`` (``_is_air``,
# ``_AIR_INDEX_TOL``) is private and this package imports no private symbol
# (credit: Optiland, optiland/optimization/constraint/physical.py,
# optiland/optiland 144468dc).
_AIR_INDEX_TOL = 1e-2

# The default merit: the closed ``kind`` set, the keys of the dict,
# the bounds of ``rings`` and ``arms``, and the defaults of the three
# optional keys (taken here, so an omitted key means the same as giving it).
_DEFAULT_MERIT_KEYS = ("kind", "rings", "arms", "weight")
_DEFAULT_MERIT_KINDS = ("spot", "wavefront")
_DEFAULT_MERIT_RINGS_RANGE = (1, 10)
_DEFAULT_MERIT_ARMS_RANGE = (3, 36)
_DEFAULT_MERIT_RINGS = 3
_DEFAULT_MERIT_ARMS = 6
_DEFAULT_MERIT_WEIGHT = 1.0
# The one fix text of the start check, true whether a
# user operand or a default-merit row made the start non-finite.
_START_CHECK_FIX = (
    "check the named operand's inputs; for DefaultMeritBlock and "
    "LateralColorBlock rows a field's rays do not reach the image: run "
    "verify_lens, then narrow that field or fix the lens"
)

# The aperture ramp: the aperture types whose value a ramp can
# step (the last is the legacy spelling Optiland's factory maps to "imageFNO",
# kept so a lens that already carries it stays rampable), the key the trial
# lens stands under while ``optimize`` runs on it, the cap on one attempt's
# optimize budget, the closed ranges of the ramp's own arguments, the
# tolerance that makes a value count as the current one or the target, and the
# one refusal text ``optimize`` may raise that a step steps over.
_RAMPABLE_APERTURE_TYPES = ("EPD", "imageFNO", "objectNA", "paraxialImageFNO")
_RAMP_KEY = "ramp:trial"
_RAMP_ATTEMPT_CAP = _MAX_SECONDS_RANGE[1]
_MAX_RAMP_STEPS_RANGE = (1, 50)
_MAX_RAMP_SECONDS_RANGE = (1, 600)
_RAMP_TOL = 1e-12
_RAMP_REFUSAL_PREFIX = f"[{Refusal.OPTIC_REFUSED}]"

# starting_points. The requests protolens, the generator Optiland calls, was
# trained on: f-number, half field in degrees and element count. It would try
# others, but the call cannot be stopped and can then take minutes.
_START_FNO = (0.95, 16)
_START_HFOV = (2, 80)
_START_ELEMENTS = (1, 18)
_START_RANGE_TEXT = (
    f"f/{_START_FNO[0]} to {_START_FNO[1]}, half field {_START_HFOV[0]} to "
    f"{_START_HFOV[1]} deg, {_START_ELEMENTS[0]} to {_START_ELEMENTS[1]} elements"
)
_START_N_RANGE = (1, 8)
_START_SEED_RANGE = (0, 2**31 - 1)
_START_EFFORTS = ("standard", "fast")
_PROJECT = Path(__file__).resolve().parents[2].as_posix()
_MODEL_FILES_FIX = (
    f'run `uv run --project "{_PROJECT}" --no-sync protolens download` on the '
    "server's machine while it is online; if the files are damaged, run the same "
    "command, but ending in `protolens download --force`; if PROTOLENS_HOME or "
    "PROTOLENS_BUNDLE is set, check that it names the right folder"
)
_START_RETRY_FIX = "try another seed, or a request nearer the middle of the range"

# The watch link. The tools whose success leaves a new lens under
# a handle, and so publishes a ``lens`` event; and the
# public session methods that are not tools and so are left unwrapped (the
# three inherited tools are excluded separately: their wrapper is built by
# ``_locked_parent_method`` and must stay exactly that).
_WATCH_LENS_TOOLS = frozenset(
    {
        "load_lens",
        "new_lens",
        "copy_lens",
        "lens_at_temperature",
        "set_system",
        "insert_surface",
        "remove_surface",
        "set_surface",
        "set_asphere",
        "image_solve",
        "scale_lens",
        "build_lens",
        "optimize",
        "ramp_aperture",
        "set_zoom",
        "starting_points",
    }
)
# The tools that ask the window for something: a viewer they are the first to
# find is not greeted, so that it keeps what the person has in it.
_WINDOW_TOOLS = ("get_viewer_lens", "setup_viewer_optimizer")
# The tools that work on a zoom lens; every other tool with a handle refuses one.
_ZOOM_TOOLS = frozenset(
    {
        "set_zoom",
        "copy_lens",
        "describe_lens",
        "first_order",
        "evaluate",
        "grade",
        "verify_lens",
        "render_layout",
        "set_surface",
        "set_asphere",
        "set_system",
        "save_lens",
        "optimize",
        "insert_surface",
        "remove_surface",
        "scale_lens",
        "tolerance_sensitivity",
        "tolerance_monte_carlo",
        "tolerance_inverse",
    }
)
# The formats that hold one lens: a zoom is not saved in them.
_ONE_LENS_SUFFIXES = (".zmx", ".seq", ".len")
_ZOOM_POSITIONS = (2, 8)
_ZOOM_GAPS = (1, 8)
_ZOOM_NAME_LENGTH = 32
_SURFACE_KEY_RE = re.compile(r"0|[1-9][0-9]*")
_TRACK_TOL = 1e-6
# Gaps of a moving surface that differ by no more than this between the positions
# have stopped moving.
_EQUAL_GAP_TOL = 1e-9
# The first warning of optimize on a zoom.
_ZOOM_FLOORS_WARNING = (
    "zoom_run: look at every position with verify_lens and evaluate. Tell the user."
)
# The same of a run without floors.
_ZOOM_RUN_WARNING = (
    "zoom_run: no thickness floors were applied: glass edges and air gaps were not "
    "held during the run, only judged at its end, and a run that fails there is not "
    "kept. Look at every position with verify_lens and evaluate. Tell the user."
)
# set_zoom says stop_size when the stop's semi-diameter varies by more than this
# fraction of its largest.
_STOP_SIZE_TOL = 0.01
_DRAWN_SIZE_NOTE = (
    "The elements are drawn as large as this position's own beam needs; a real "
    "element has one size, the largest over all positions "
    "(largest_semi_diameters of verify_lens)."
)
_WATCH_UNWRAPPED = frozenset({"close"})

# The sentence of Optiland's .zmx reader for a glass it cannot make
# (optiland/fileio/zemax/reader/parser.py); group 1 is the glass.
_READER_NO_GLASS = re.compile(r"^Surface \d+: glass (.+?) is not in the GCAT catalogs ")
# As that reader takes them (optiland/fileio/zemax/reader/_glass.py): a six-digit
# MIL glass number, and the nd, vd that OpticStudio writes beside a catalog glass.
_MIL_NUMBER_RE = re.compile(r"\d{3}\.?\d{3}")
_ZMX_PLACEHOLDER = (1.5, 40.0)
_GLASS_DATA_FIX = (
    "in a copy of the file, write the GLAS line of each such glass as "
    '"GLAS <name> 0 0 <nd> <vd>" with the values of the maker\'s data sheet, and '
    "load the copy; set_surface can then give the surface a listed glass"
)
_GLASS_FIX = (
    "ask the person for a folder with the glass catalogs of these names, such as "
    "SCHOTT.AGF (OpticStudio keeps them in Documents/Zemax/Glasscat, glass makers "
    "offer theirs for download), and to set the environment variable "
    "OPTILAND_AGF_PATH to that folder and restart the program that started this "
    "server. Without them: " + _GLASS_DATA_FIX
)


# The token of the client's call now being served: the server sets it for each
# tool call and cancels it when the client cancels that call (Esc) or goes away.
# A worker thread gets a copy of the context, so each call sees its own.
CALL_TOKEN: contextvars.ContextVar[CancelToken | None] = contextvars.ContextVar(
    "optivibe_call_token", default=None
)


# How long get_viewer_lens waits for the viewer's reply, in seconds.
VIEWER_REPLY_TIMEOUT = 5.0
# How long open_viewer waits for the window it started, and how often it looks.
VIEWER_START_TIMEOUT = 60.0
_VIEWER_START_STEP = 0.2


def _refuse_cancelled(token: CancelToken | None) -> None:
    """Refuse ``[cancelled]`` when the client has cancelled this call."""
    if token is not None and token.cancelled:
        raise refuse(Refusal.CANCELLED, "the call was cancelled.")


def _new_cancel_token() -> CancelToken:
    """Return the cancel token of one run: Optiland's own, and patchable.

    A module-level function rather than ``CancelToken`` spelled at the call
    sites, so a test can hand out a token of its own — a pre-cancelled one, to
    pin what a STOP that arrived before the run was armed does.

    A call cancelled before it got the session lock never comes here
    (:meth:`DesignSession._watch_invoke` refuses it). A STOP, or a cancel, that
    comes after that and before the run is armed finds the run pre-cancelled.

    Returns:
        The token of the call being served (:data:`CALL_TOKEN`), or a new one
        when the session is used directly.
    """
    token = CALL_TOKEN.get()
    return CancelToken() if token is None else token


def _ramp_clock() -> float:
    """Return the ramp's clock in seconds: monotonic, and patchable.

    A module-level function rather than ``time.monotonic`` spelled at the call
    site, so the ramp's tests can hand out readings of their own and pin what
    the time budget does.
    """
    return time.monotonic()


def _number(name: str, value: Any, *, positive: bool = False) -> float:
    """Return ``value`` as a finite float, or raise a ValueError naming ``name``.

    A ``bool`` is refused: it would coerce silently to 1.0 or 0.0, which is a
    number to Optiland and a mistake from a caller.
    """
    if isinstance(value, bool):
        raise refuse(Refusal.BAD_INPUT, f"{name} must be a number, got {value!r}.")
    try:
        number = float(value)
    except OverflowError:
        raise refuse(
            Refusal.OUT_OF_RANGE, f"{name} is too large to be a number."
        ) from None
    except (TypeError, ValueError):
        raise refuse(
            Refusal.BAD_INPUT, f"{name} must be a number, got {value!r}."
        ) from None
    if not math.isfinite(number):
        raise refuse(Refusal.OUT_OF_RANGE, f"{name} must be finite, got {value!r}.")
    if positive and number <= 0:
        raise refuse(
            Refusal.OUT_OF_RANGE, f"{name} must be greater than 0, got {value!r}."
        )
    return number


def _numbers(
    name: str,
    values: Sequence[Any],
    maximum: int,
    *,
    positive: bool = False,
) -> list[float]:
    """Validate a non-empty list of at most ``maximum`` finite numbers."""
    if not isinstance(values, list | tuple) or not 1 <= len(values) <= maximum:
        raise refuse(
            Refusal.OUT_OF_RANGE, f"{name} must be a list of 1 to {maximum} numbers."
        )
    return [_number(f"{name}[{i}]", v, positive=positive) for i, v in enumerate(values)]


def _weights(name: str, values: Sequence[Any] | None, count: int) -> list[float]:
    """Validate optional weights (greater than 0, finite); default is all ones."""
    if values is None:
        return [1.0] * count
    if not isinstance(values, list | tuple) or len(values) != count:
        raise refuse(
            Refusal.BAD_INPUT, f"{name} must have {count} entries, one per entry above."
        )
    return [_number(f"{name}[{i}]", v, positive=True) for i, v in enumerate(values)]


def _named(what: str, value: Any, valid: Sequence[str]) -> None:
    """Refuse ``value`` unless it is one of ``valid``, before Optiland is asked.

    A name the caller misspelled is a naming mistake, not an optical one, so it
    is refused ``[unknown_name]`` with the whole valid set and the close
    matches. Checking it here rather than letting Optiland's
    factory do it keeps the code and the message the same whatever Optiland's
    own error for that name would have been.

    Args:
        what: What the argument is called in the message, such as "field type".
        value: The name the caller gave.
        valid: Every name that would be accepted.
    """
    if value not in valid:
        raise refuse(
            Refusal.UNKNOWN_NAME,
            f"Unknown {what} {value!r}. Available: {', '.join(valid)}."
            f"{did_you_mean(str(value), valid)}",
        )


def _field_type_name(lens: Optic) -> str | None:
    """Return the field type of a lens as ``describe_lens`` reports it, or None.

    Optiland keeps no public string of its own on a field definition: the name
    it gives is the class name of the ``BaseFieldDefinition`` subclass, so
    "angle" reads back as "AngleField". Reading it from the lens, rather than
    echoing the argument, is what lets ``set_system`` see a field-type-only
    change as the change it is.

    Args:
        lens: The lens to read.

    Returns:
        The class name of the lens's field definition, or None while it has
        none, as a lens still being built does.
    """
    definition = lens.fields.field_definition
    return None if definition is None else type(definition).__name__


def _finite_or_none(value: Any) -> float | None:
    """Return ``value`` as a float, or None when it is not finite."""
    number = float(be.to_numpy(value))
    return number if math.isfinite(number) else None


def _has_stop(lens: Optic) -> bool:
    return any(surface.is_stop for surface in lens.surfaces)


def _readback(lens: Optic) -> dict[str, Any]:
    """Re-read the system settings from the lens itself.

    The field type is read from the lens as well, not echoed from the call:
    two lenses can hold the same fields under different field types, and a
    write that changes only the type is a change, not ``[no_effect]``.
    """
    return json_safe(
        {
            "aperture": lens.aperture.to_dict() if lens.aperture else None,
            "field_type": _field_type_name(lens),
            "fields": [
                {"y": f.y, "x": f.x, "vx": f.vx, "vy": f.vy, "weight": f.weight}
                for f in lens.fields
            ],
            "wavelengths": [
                {"um": w.value, "weight": w.weight, "primary": w.is_primary}
                for w in lens.wavelengths
            ],
            "ray_aiming": dict(lens.ray_tracer.ray_aiming_config),
        }
    )


def _x_field_warnings(lens: Optic) -> list[str]:
    """Say which x values the fields of ``lens`` have, which set_system drops."""
    values = [float(be.to_numpy(f.x)) for f in lens.fields]
    values = [value for value in values if value != 0.0]
    if not values:
        return []
    listed = ", ".join(f"{value:.4g}" for value in values[:5])
    if len(values) > 5:
        listed += f", and {len(values) - 5} more"
    return [
        "x_fields: this lens had fields with an x value, and set_system gives y "
        f"fields only, so they are gone (x was {listed}). Tell the user."
    ]


_AIMING_ON = (
    'ray_aiming: this lens came with paraxial aiming; real aiming ("robust") is now '
    'on, so its numbers can differ. set_system with ray_aiming "paraxial" goes back.'
)


_TELECENTRIC_OFF = (
    "telecentric: the setting of a telecentric object space is off now: Optiland "
    "has it only with objectNA and fields by height. With real ray aiming the stop "
    "decides anyway."
)


def _end_telecentric(lens: Optic) -> list[str]:
    """Take a telecentric object space off a lens Optiland cannot trace with it.

    Args:
        lens: The lens with its new aperture and fields, always a copy; changed
            in place.

    Returns:
        The warning that says so, or nothing when the setting stays or was off.
    """
    if not design_verify.telecentric_problems(lens):
        return []
    lens.fields.set_telecentric(False)
    return [_TELECENTRIC_OFF]


def _real_aiming(lens: Optic) -> list[str]:
    """Put real ray aiming on a loaded lens that came with paraxial aiming.

    Args:
        lens: The lens just loaded; changed in place.

    Returns:
        The warning that says so, or nothing when the lens keeps its aiming.
    """
    if lens.ray_tracer.ray_aiming_config["mode"] != "paraxial":
        return []
    lens.ray_tracer.set_aiming("robust")
    return [_AIMING_ON]


def _check_ray_aiming(ray_aiming: str) -> None:
    """Refuse a ray aiming mode that Optiland does not have."""
    if ray_aiming not in _RAY_AIMING:
        raise refuse(
            Refusal.UNKNOWN_NAME,
            f"Unknown ray_aiming '{ray_aiming}'. Available: "
            f"{', '.join(_RAY_AIMING)}."
            f"{did_you_mean(str(ray_aiming), _RAY_AIMING)}",
        )


def _require_aiming_alone(
    missing: list[str], extras: list[str], ray_aiming: str | None
) -> None:
    """Refuse a set_system call without the whole system that is not aiming only.

    Args:
        missing: The names of the six system arguments that were not given, at
            least one.
        extras: The names of the weights and vignetting that were given.
        ray_aiming: The aiming given, or None.

    Raises:
        ValueError: ``[bad_input]`` unless none of the six and no extra is
            given and ``ray_aiming`` is.
    """
    if len(missing) < 6:
        message = (
            "set_system takes aperture_type, aperture_value, field_type, fields, "
            "wavelengths and primary_index together; missing: "
            f"{', '.join(missing)}."
        )
    elif extras:
        message = f"the whole system is needed with {', '.join(extras)}."
    elif ray_aiming is None:
        message = "set_system needs the whole system, or ray_aiming or rim alone."
    else:
        return
    raise refuse(
        Refusal.BAD_INPUT,
        message,
        fix="give all six, or only handle with ray_aiming, rim or both",
    )


def _sample_row(name: str) -> dict[str, Any]:
    """Return EFL, F/# and field for one sample; nulls come with a reason."""
    row: dict[str, Any] = {
        "name": name,
        "efl_mm": None,
        "fno": None,
        "field_type": None,
        "max_field": None,
        "notes": [],
    }
    try:
        lens = getattr(samples, name)()
    except Exception as exc:
        row["notes"].append(f"could not be built: {type(exc).__name__}: {exc}")
        return row
    for key, getter in (
        ("efl_mm", lambda: lens.paraxial.f2()),
        ("fno", lambda: lens.paraxial.FNO()),
        ("max_field", lambda: lens.fields.max_field),
    ):
        try:
            row[key] = _finite_or_none(getter())
        except Exception as exc:
            row["notes"].append(f"{key} not available: {type(exc).__name__}: {exc}")
        else:
            if row[key] is None:
                row["notes"].append(f"{key} is not finite (afocal or undefined)")
    definition = lens.fields.field_definition
    row["field_type"] = None if definition is None else type(definition).__name__
    return row


#: Every refusal code, as it appears between the brackets of a refusal text.
_REFUSAL_CODES = frozenset(code.value for code in Refusal)


def _is_refusal_text(text: str) -> bool:
    """Whether a message starts with a refusal this module could have made.

    A refusal reads ``[code] problem. Fix: remedy`` with ``code`` a
    ``Refusal`` value: a bracketed text whose code is not one of
    them is not one of ours, and :func:`_fail_as` wraps it instead of
    passing it through.
    """
    if not text.startswith("["):
        return False
    end = text.find("]")
    return end > 1 and text[1:end] in _REFUSAL_CODES


@contextlib.contextmanager
def _fail_as(what: str, *, fix: str | None = None) -> Iterator[None]:
    """Turn a failure inside Optiland into an ``[optic_refused]`` refusal.

    A refusal this module raised itself (its message starts with ``[`` + a
    real ``Refusal`` value + ``]``, see :func:`_is_refusal_text`) is passed
    through untouched; any other ``ValueError`` is wrapped.

    Args:
        what: What the tool was trying to do; it starts the message.
        fix: The remedy to carry; ``None`` takes the default of
            ``OPTIC_REFUSED``, which tells the agent to check the lens with
            ``verify_lens`` — pass a ``fix`` where that is not the next step.

    Yields:
        Nothing; the enclosed block runs under this guard.
    """
    try:
        yield
    except ValueError as exc:
        if _is_refusal_text(str(exc)):
            raise
        raise refuse(Refusal.OPTIC_REFUSED, f"{what}: {exc}", fix=fix) from exc
    except Exception as exc:
        raise refuse(
            Refusal.OPTIC_REFUSED, f"{what}: {type(exc).__name__}: {exc}", fix=fix
        ) from exc


def _index(name: str, value: Any) -> int:
    """Return ``value`` as an int, or raise a refusal naming ``name``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise refuse(Refusal.BAD_INPUT, f"{name} must be an integer, got {value!r}.")
    return value


def _length(name: str, value: Any, *, allow_infinite: bool = False) -> float:
    """Return a radius or thickness as a float, or raise a refusal naming it.

    ``value`` is a number, the text of a plain decimal number (without a unit),
    or "Infinity"/"-Infinity" (what ``describe_lens`` writes for an infinite
    value), which ``allow_infinite`` decides on. A ``bool`` is refused: it would
    coerce silently to 1.0 or 0.0 mm.
    """
    if isinstance(value, bool):
        raise refuse(Refusal.BAD_INPUT, f"{name} must be a number, got {value!r}.")
    if isinstance(value, str):
        if value == "Infinity":
            number = math.inf
        elif value == "-Infinity":
            number = -math.inf
        else:
            fix = "send a plain number in mm, such as 12.5, without a unit"
            or_infinity = ""
            if allow_infinite:
                fix += ', or "Infinity"'
                or_infinity = ", or the string 'Infinity'"
            match = _NUMBER_TEXT_RE.fullmatch(value)
            number = float(match[1]) if match else 0.0
            if math.isinf(number):
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"{name} is too large to be a number.",
                    fix=fix,
                )
            if match is None or match[2]:
                if match:
                    # + 0.0 turns -0.0 into 0.0; repr keeps every digit.
                    plain = repr(number + 0.0).removesuffix(".0")
                    fix = f"send {plain}, without the unit"
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"{name} must be a number{or_infinity}, got {value!r}.",
                    fix=fix,
                )
    else:
        try:
            number = float(be.to_numpy(value))
        except OverflowError:
            raise refuse(
                Refusal.OUT_OF_RANGE, f"{name} is too large to be a number."
            ) from None
        except (TypeError, ValueError):
            raise refuse(
                Refusal.BAD_INPUT, f"{name} must be a number, got {value!r}."
            ) from None
    if math.isnan(number):
        raise refuse(Refusal.OUT_OF_RANGE, f"{name} must not be NaN, got {value!r}.")
    if not math.isfinite(number) and not allow_infinite:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"{name} must be finite here, got {value!r}.",
            fix="only a radius or the object distance may be infinite; give a "
            "finite value",
        )
    return number


def _refuse_behind(distance: float) -> None:
    """Refuse an object at minus infinity, which is behind the lens."""
    if distance == -math.inf:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            "the object distance must not be -Infinity: that is behind the lens",
            fix='give "Infinity" for an object far away',
        )


def _check_curvature(radius: float | None, conic: float, where: str) -> None:
    """Refuse a conic on a surface that cannot carry one.

    A conic has no effect on a flat surface. ``radius`` is the one the surface
    will end up with (None when the geometry has no radius), ``where`` is what
    the message names.
    """
    if conic != 0 and (radius is None or not math.isfinite(radius)):
        shape = "is planar" if radius is not None else "has no radius"
        raise refuse(
            Refusal.BAD_INPUT,
            f"{where} {shape}, where a conic does nothing.",
            fix="set a finite radius first, which upgrades a planar surface to "
            "a standard sphere",
        )


def _asphere_terms(value: Any) -> list[float]:
    """Return the ``coefficients`` of set_asphere as floats, or refuse them."""
    if not isinstance(value, list | tuple):
        raise refuse(
            Refusal.BAD_INPUT,
            f"coefficients must be a list of numbers, got {value!r}.",
        )
    terms: list[float] = []
    for i, item in enumerate(value):
        number = math.nan
        if isinstance(item, numbers.Real) and not isinstance(item, bool):
            with contextlib.suppress(OverflowError):
                number = float(item)
        if not math.isfinite(number):
            raise refuse(
                Refusal.BAD_INPUT,
                f"coefficients[{i}] must be a finite number, got {item!r}.",
            )
        terms.append(number)
    if len(terms) > _MAX_ASPHERE_TERMS:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"coefficients takes at most {_MAX_ASPHERE_TERMS} terms, r^4 to r^18, "
            f"got {len(terms)}.",
        )
    return terms


def _r2_term(geometry: Any) -> float:
    """Return the r^2 coefficient of an even asphere, 0 for any other geometry.

    A nonzero one adds vertex curvature to the radius. No tool here makes it, so
    it comes only from a file.
    """
    if type(geometry) is not EvenAsphere or not len(geometry.coefficients):
        return 0.0
    return _scalar(geometry.coefficients[0])


def _band(wavelengths: Sequence[Any]) -> tuple[float, float] | None:
    """Return the smallest and largest of the wavelengths in um, or None."""
    values = [float(w) for w in wavelengths]
    return (min(values), max(values)) if values else None


def _data_sets(name: str) -> list[tuple[str, float, float]]:
    """Return the data sets of a material, as (author, shortest, longest) in um.

    They are the files ``main/<name>/<author>.yml`` of Optiland's database, the
    name compared without case, each once and in the database's order.
    """
    table = MaterialRegistry.instance().built_in_df
    found: dict[str, tuple[str, float, float]] = {}
    for filename, low, high in zip(
        table["filename"],
        table["min_wavelength"],
        table["max_wavelength"],
        strict=True,
    ):
        parts = str(filename).split("/")
        if len(parts) != 3 or parts[0] != "main" or parts[1].lower() != name.lower():
            continue
        author = parts[2].rsplit(".", 1)[0]
        found.setdefault(str(filename), (author, float(low), float(high)))
    return list(found.values())


def _glass_catalogs(name: str) -> list[str]:
    """Return the catalogs with a glass file of this name, in alphabetical order.

    They are the folders ``glass/<catalog>`` of Optiland's database that hold,
    at any depth, a file whose stem is the name, compared without case.
    """
    found = set()
    for filename in MaterialRegistry.instance().built_in_df["filename"]:
        parts = str(filename).split("/")
        stem = parts[-1].rsplit(".", 1)[0]
        if len(parts) >= 3 and parts[0] == "glass" and stem.lower() == name.lower():
            found.add(parts[1])
    return sorted(found)


def _author_material(raw: str, author: str) -> Material | None:
    """Return the material of one data set, ``main/<raw>/<author>.yml``, or None.

    None when Optiland does not take exactly that file for the reference.
    """
    with contextlib.suppress(ValueError):
        material = Material(raw, reference=author, match_policy=MatchPolicy.STRICT)
        file = Path(material.filename)
        folder = file.parent
        found = (folder.parent.name, folder.name.lower(), file.stem)
        if found == ("main", raw.lower(), author):
            return material
    return None


def _strict_material(raw: str, catalog: str | None) -> Material:
    """Return the material of a glass name, matched strictly.

    ``catalog`` may also be the author of one of the material's data sets; then
    that very data set is taken.

    Raises:
        ValueError: Optiland's refusal of ``raw`` with ``catalog``.
    """
    try:
        return Material(raw, catalog=catalog, match_policy=MatchPolicy.STRICT)
    except ValueError:
        if catalog is None:
            raise
        for author, _, _ in _data_sets(raw):
            if author.lower() != catalog.lower():
                continue
            material = _author_material(raw, author)
            if material is not None:
                return material
        raise


def _data_set_refusal(
    raw: str, catalog: str | None, band: tuple[float, float] | None
) -> ValueError | None:
    """Return the refusal that lists the data sets of a material, or None.

    With a band, the list holds the sets that cover all of it, or, when none of
    those resolves, all sets. For a name that is a catalog glass too, the
    catalogs that resolve it are named first.

    Returns:
        The ``[unknown_material]`` refusal, or None when no data set of ``raw``
        resolves.
    """
    sets = _data_sets(raw)
    if not sets:
        return None

    def resolved(
        rows: list[tuple[str, float, float]],
    ) -> tuple[list[str], list[str], bool]:
        authors: list[str] = []
        entries: list[str] = []
        for position, (author, low, high) in enumerate(rows):
            if _author_material(raw, author) is None:
                continue
            authors.append(author)
            known = math.isfinite(low) and math.isfinite(high)
            entries.append(f"{author} ({low:g} to {high:g} um)" if known else author)
            if len(authors) == _MAX_LISTED_SETS:
                return authors, entries, position + 1 < len(rows)
        return authors, entries, False

    authors: list[str] = []
    note = ""
    untried = sets
    if band is not None:
        covering = [row for row in sets if all(holds(row[1], row[2], w) for w in band)]
        authors, entries, more = resolved(covering)
        if not authors:
            untried = [row for row in sets if row not in covering]
            low, high = band
            span = f"{low:g}" if low == high else f"{low:g} to {high:g}"
            note = f"none covers {span} um: "
    if not authors:
        authors, entries, more = resolved(untried)
    if not authors:
        return None
    catalogs = _resolving_catalogs(raw)
    value = raw if catalog is None else [raw, catalog]
    head = f"Unknown material {json.dumps(value)}: "
    if catalogs:
        if len(catalogs) == 1:
            glass = (
                f"in the catalog {catalogs[0]}, give {json.dumps([raw, catalogs[0]])}"
            )
        else:
            listed = f"{', '.join(catalogs[:-1])} or {catalogs[-1]}"
            glass = f"in several catalogs, give [name, catalog] with {listed}"
        if catalog is None:
            head += "it"
        else:
            head += f"no catalog or data set of that name fits. {json.dumps(raw)}"
        head += f" is a glass {glass}; it also has data sets by author."
        fix = "give [name, catalog] or [name, author] with one of those listed"
    else:
        if catalog is None:
            head += "it has data sets by author."
        else:
            head += f"{json.dumps(raw)} has no usable data set of that name."
        fix = "give [name, author] with one of the authors listed"
    return refuse(
        Refusal.UNKNOWN_MATERIAL,
        f"{head} Name one, like {json.dumps([raw, authors[0]])}: {note}"
        f"{', '.join(entries)}{', and more' if more else ''}",
        fix=fix,
    )


def _resolving_catalogs(raw: str) -> list[str]:
    """Return the catalogs of ``_glass_catalogs`` that resolve the name, sorted."""
    catalogs = []
    for found in _glass_catalogs(raw):
        with contextlib.suppress(ValueError):
            Material(raw, catalog=found, match_policy=MatchPolicy.STRICT)
            catalogs.append(found)
    return catalogs


def _material_value(
    value: Any,
    *,
    name: str = "material",
    band: tuple[float, float] | None = None,
) -> BaseMaterial:
    """Resolve a material argument with ``MatchPolicy.STRICT``.

    ``value`` is "air" (any case), a glass name such as "N-BK7",
    [name, catalog] such as ["N-BK7", "schott"], or [name, author] for a
    material with several data sets, such as ["Ge", "Burnett"]. "air" takes no
    catalog: ["air", catalog] is refused. A list of one name is that name.

    Args:
        value: The material argument.
        name: What the argument is called in a refusal.
        band: The shortest and longest wavelength in um of the lens, or None.
            It only narrows the data sets a refusal lists.

    Returns:
        The material, ready for ``optic.updater.set_material``.
    """
    if (
        isinstance(value, list | tuple)
        and len(value) == 1
        and isinstance(value[0], str)
    ):
        value = value[0]
    if isinstance(value, str):
        raw, catalog = value, None
    elif (
        isinstance(value, list | tuple)
        and len(value) == 2
        and all(isinstance(item, str) for item in value)
    ):
        raw, catalog = value
    else:
        raise refuse(
            Refusal.BAD_INPUT,
            f'{name} must be "air", a glass name such as "N-BK7", or '
            f"[name, catalog], got {value!r}.",
        )
    if raw.lower() == "air":
        if catalog is not None:
            raise refuse(
                Refusal.BAD_INPUT,
                f'{name} must not pair "air" with a catalog: air is not in a '
                f"glass catalog, got {value!r}.",
                fix='drop the catalog, or give a glass name such as "N-BK7"',
            )
        return IdealMaterial(n=1.0, k=0.0)
    try:
        return _strict_material(raw, catalog)
    except ValueError as exc:
        listed = _data_set_refusal(raw, catalog, band)
        if listed is not None:
            raise listed from exc
        if catalog is None:
            try:
                holders = _resolving_catalogs(raw)
            except Exception:  # noqa: BLE001 - then Optiland's own message stands
                holders = []
            if len(holders) > 1:
                raise refuse(
                    Refusal.UNKNOWN_MATERIAL,
                    f"{json.dumps(raw)} is in several catalogs. Name one, like "
                    f"{json.dumps([raw, holders[0]])}: {', '.join(holders)}.",
                    fix="give [name, catalog] with one of those listed",
                ) from exc
        text = str(exc)
        # Material's own message already carries did_you_mean candidates when
        # nothing matches; add them only when it does not. The words below are
        # the ones those messages contain; the bare word "catalog" is not one
        # of them, because it would hide the candidates for a misspelled name
        # given with its (correct) catalog.
        offered = ("Did you mean", "candidates", "multiple catalogs")
        if not any(word in text for word in offered):
            try:
                pool = MaterialRegistry.instance().list_materials(catalog)
            except Exception as lookup_exc:
                raise refuse(
                    Refusal.UNKNOWN_NAME,
                    f"Could not list the materials of catalog {catalog!r} for "
                    f"{name} {raw!r}: {type(lookup_exc).__name__}: {lookup_exc}",
                    fix="give a plain glass name without a catalog, or a "
                    "catalog the database knows",
                ) from lookup_exc
            text = f"{text}{did_you_mean(raw, pool)}"
        raise refuse(
            Refusal.UNKNOWN_MATERIAL, f"Unknown material {value!r}: {text}"
        ) from exc


def _scalar(value: Any) -> float:
    """Return a backend scalar or one-element array as a plain float.

    ``np.ravel(...)[0]`` matches ``design/optimize.py`` and Optiland's
    physical constraints: Optiland hands back 1-d one-element arrays for
    some outputs (``f2()``, ``thickness``, ``operand.value``), and passing
    those to ``float`` directly is deprecated and a future ``TypeError``.
    """
    return float(np.ravel(be.to_numpy(value))[0])


def _number_or_none(value: Any) -> float | None:
    """Return a backend scalar as a float, or None when the value is absent."""
    return None if value is None else _scalar(value)


def _stop_index(lens: Optic) -> int | None:
    """Return the index of the stop, or None while the lens has none.

    The lens may have no stop while it is being built, so this reads the flags
    rather than ``surfaces.stop_index``, which raises when there is no stop.
    """
    for index, surface in enumerate(lens.surfaces):
        if surface.is_stop:
            return index
    return None


def _stop_size_warning(
    names: Sequence[str], sizes: Sequence[float | None]
) -> list[str]:
    """Return the warning of a stop that changes size with the zoom, or nothing.

    Args:
        names: The positions' names.
        sizes: The stop's semi-diameter in mm at each position.

    Returns:
        One ``stop_size`` warning when every size is a finite number above 0 and
        they differ by more than 1 % of the largest, else an empty list.
    """
    if not all(v is not None and math.isfinite(v) and v > 0.0 for v in sizes):
        return []
    if not max(sizes) - min(sizes) > _STOP_SIZE_TOL * max(sizes):
        return []
    listed = ", ".join(f"{n} {v:.4g}" for n, v in zip(names, sizes, strict=True))
    return [
        f"stop_size: the stop's semi-diameter is {listed} mm, so it needs an iris "
        "that changes with the zoom."
    ]


def _add_zoom_sizes(
    result: dict[str, Any],
    sizes: dict[int, float],
    missing: list[str],
    narrow: list[str],
) -> None:
    """Add what ``_zoom_sizes`` found to the answer of verify_lens or grade.

    Args:
        result: The answer, changed in place.
        sizes: The largest semi-diameter in mm per surface over all positions.
        missing: The names of the positions that are not in ``sizes``.
        narrow: The names of the positions whose own warnings are not in the
            answer and that are in ``sizes`` with the paraxial aiming only.
    """
    result["largest_semi_diameters"] = {
        str(surface): size for surface, size in sorted(sizes.items())
    }
    notes = []
    if missing:
        notes.append(
            "not traced or judged, so without a beam in the sizes used here: "
            f"{', '.join(missing)}."
        )
    if narrow:
        notes.append(
            f"{', '.join(narrow)}: only the sizes of the paraxial aiming, whose beam "
            "can be narrower."
        )
    if notes:
        result["warnings"].append("zoom_sizes: " + " ".join(notes))


def _position_number(name: str, value: Any, zoom: Zoom) -> int:
    """Return ``value`` as the index of a position of ``zoom``.

    Args:
        name: What the value is called in a refusal.
        value: What the caller gave, not null.
        zoom: The table that says which positions there are.

    Returns:
        The index, from 0.

    Raises:
        ValueError: ``[bad_input]`` for what is not a whole number;
            ``[out_of_range]`` for a position the zoom does not have.
    """
    index = _index(name, value)
    if not 0 <= index < len(zoom.names):
        listed = ", ".join(f"{i} {label}" for i, label in enumerate(zoom.names))
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"{name} must be from 0 to {len(zoom.names) - 1}, got {index}. "
            f"The positions are {listed}.",
        )
    return index


def _row_position(where: str, value: Any, zoom: Zoom | None) -> int | None:
    """Check the ``position`` of a row of ``optimize``; null counts as left out.

    Raises:
        ValueError: ``[bad_input]`` on a plain lens, and what ``_position_number``
            raises.
    """
    if value is None:
        return None
    if zoom is None:
        raise refuse(
            Refusal.BAD_INPUT,
            f"{where} gives position, but this lens is no zoom.",
            fix="leave position out",
        )
    return _position_number(f"{where}.position", value, zoom)


def _variable_places(
    kind: str, surface: int, position: int | None, zoom: Zoom | None
) -> list[int | None]:
    """Say at which positions a variable stands on its own.

    Args:
        kind: The variable's type.
        surface: The variable's surface.
        position: The row's ``position``, or None.
        zoom: The table of a zoom, or None for a plain lens.

    Returns:
        ``[None]`` for a variable that is one for the whole lens; else the
        positions of a moving gap, each with a value of its own.
    """
    if zoom is None or kind != "thickness" or surface not in zoom.surfaces:
        return [None]
    return list(range(len(zoom.names))) if position is None else [position]


def _row(lens: Optic, index: int) -> dict[str, Any]:
    """Return one surface of a lens, re-read from it.

    A geometry with no radius, or no material, reports null: a lens loaded from
    a file can hold surface types no tool here makes. An even asphere also gives
    ``asphere``, its r^4, r^6, ... terms, and ``asphere_r2`` when that term is
    not zero.
    """
    surface = lens.surfaces[index]
    geometry = surface.geometry
    row = {
        "index": index,
        "surface": type(surface).__name__,
        "geometry": type(geometry).__name__,
        "radius": _number_or_none(getattr(geometry, "radius", None)),
        "thickness": _scalar(surface.thickness),
        "conic": _number_or_none(getattr(geometry, "k", 0.0)),
        "material": getattr(surface.material_post, "display_name", None),
        "is_stop": bool(surface.is_stop),
    }
    if type(geometry) is EvenAsphere:
        row["asphere"] = [_scalar(c) for c in geometry.coefficients[1:]]
        if _r2_term(geometry) != 0:
            row["asphere_r2"] = _r2_term(geometry)
    return json_safe(row)


def _table(lens: Optic) -> list[dict[str, Any]]:
    """Return every surface of a lens, re-read from it."""
    return [_row(lens, i) for i in range(len(lens.surfaces))]


_FLAT_KEY = "Flat"


def _flat_signature(signature: Any) -> Any:
    """Compare a flat geometry by radius value, not by geometry class name.

    ``Plane`` and a ``StandardGeometry`` with an infinite radius and zero
    conic are the same surface, but their ``to_dict`` differ in the geometry
    ``type`` and in the sign of the infinity, so a write that changes nothing
    would look like a change. Map every such geometry onto one key; a flat
    geometry carrying a conic (which no tool here builds) is left as it is.
    """
    if not isinstance(signature, dict):
        return signature
    geometry = signature.get("geometry")
    if not isinstance(geometry, dict):
        return signature
    if geometry.get("radius") not in ("Infinity", "-Infinity"):
        return signature
    if geometry.get("conic", 0.0) != 0.0:
        return signature
    flat = {
        key: value
        for key, value in geometry.items()
        if key not in ("type", "radius", "conic")
    }
    flat["type"] = _FLAT_KEY
    flat["radius"] = "Infinity"
    return {**signature, "geometry": flat}


def _signature(lens: Optic, index: int) -> Any:
    """Return everything that identifies one surface, for the change test.

    The row a client sees leaves out the catalog, the decenters and tilts and
    the terms of most geometry types, so a call that changes only one of them would be
    mistaken for a write with no effect. Radii are compared by value through
    :func:`_flat_signature`, not by geometry class name.
    """
    return _flat_signature(json_safe(lens.surfaces[index].to_dict()))


def _lens_signature(lens: Optic) -> Any:
    """Return everything that identifies every surface of a lens."""
    return [_flat_signature(json_safe(s.to_dict())) for s in lens.surfaces]


def _aperture(lens: Optic) -> Any:
    """Return the aperture of a lens, re-read from it."""
    return None if lens.aperture is None else json_safe(lens.aperture.to_dict())


def _state(lens: Optic) -> dict[str, Any]:
    """Return the read-back a mutating surface tool reports."""
    return {
        "num_surfaces": len(lens.surfaces),
        "has_stop": _stop_index(lens) is not None,
        "stop_index": _stop_index(lens),
        "surfaces": _table(lens),
    }


def _color_growth(start: Optic, kept: Optic) -> tuple[float, float, float] | None:
    """Measure how much the chief ray's color spread grew from ``start`` to ``kept``.

    The spread has to grow by more than a quarter of the kept lens's Airy radius
    and by more than a tenth of what it was. The radius is of the working F/# for
    an object at a finite distance, and of the paraxial one at infinity.

    Args:
        start: The lens a run began with.
        kept: The lens the run keeps.

    Returns:
        The spread before and after in um and the growth in Airy radii, or None
        without such a growth, or without a working F/# at a finite distance. What
        another reading raises is raised.
    """
    before = chief_ray_color_spread(start)
    after = chief_ray_color_spread(kept)
    if before is None or after is None:
        return None
    if math.isfinite(design_verify.object_distance(kept)):
        try:
            fno = working_fno(kept)
        except MetricRefused:
            return None
    else:
        fno = abs(_scalar(kept.paraxial.FNO()))
    airy = 1.22 * _scalar(kept.primary_wavelength) * fno
    growth = after - before
    if not (all(map(math.isfinite, (before, after, airy))) and airy > 0):
        return None
    if not (growth > 0.25 * airy and growth > 0.10 * before):
        return None
    return before, after, growth / airy


def _color_growth_warning(start: Optic, kept: Optic) -> str | None:
    """Say that the chief ray's color spread grew from ``start`` to ``kept``.

    Args:
        start: The lens a run began with.
        kept: The lens the run keeps.

    Returns:
        The warning, or None without a growth as ``_color_growth`` counts it or
        when a reading fails.
    """
    try:
        growth = _color_growth(start, kept)
        if growth is None:
            return None
        before, after, radii = growth
        return (
            "lateral_color: the largest color spread of the chief ray grew from "
            f"{before:.3g} to {after:.3g} um, by {radii:.2g} Airy radii. "
            "To hold it, add lateral_color or rms_wavefront_all rows to the merit. "
            "Tell the user."
        )
    except Exception:  # a report only: it never changes the result of a run
        return None


def _focal_length_move(start: Optic, kept: Optic) -> tuple[float, float, bool] | None:
    """Measure how far the focal length moved from ``start`` to ``kept``.

    A move of more than 1 % of the start's counts. A lens whose focal length is
    more than 200 entrance pupil diameters long is afocal in practice, and two
    such lenses are not compared.

    Args:
        start: The lens a run began with.
        kept: The lens the run keeps.

    Returns:
        The focal length before and after in mm and whether the start was
        afocal, or None without such a move. What a reading raises is raised.
    """
    before, after = (_scalar(lens.paraxial.f2()) for lens in (start, kept))
    if math.isnan(before) or math.isnan(after):
        return None
    afocal = []
    for lens, f2 in ((start, before), (kept, after)):
        if math.isinf(f2):
            afocal.append(True)
            continue
        pupil = _scalar(lens.paraxial.EPD())
        if not pupil > 0:
            return None
        afocal.append(abs(f2 / pupil) > 200)
    if all(afocal):
        return None
    if math.isfinite(before) and abs(after - before) <= 0.01 * abs(before):
        return None
    return before, after, afocal[0]


def _focal_length_warning(start: Optic, kept: Optic, operands: Any) -> str | None:
    """Say that the focal length moved and no row of the merit sets it.

    Args:
        start: The lens a run began with.
        kept: The lens the run keeps.
        operands: The merit's operand rows, each with its ``name``, or None.

    Returns:
        The warning, or None without a move as ``_focal_length_move`` counts it,
        with an f1 or f2 row, or when a reading fails.
    """
    try:
        if any(row["name"] in ("f1", "f2") for row in operands or ()):
            return None
        move = _focal_length_move(start, kept)
        if move is None:
            return None
        before, after, afocal = move
        # adding 0.0 writes a minus zero as 0
        old, new = (f"{value + 0.0:.4g}" for value in (before, after))
        row = f'{{"name": "f2", "target": {old}}}'
        hold = (
            ""
            if afocal
            else f"To hold it, add {row} to operands; if the change is wanted, "
            "ignore this. "
        )
        return (
            f"focal_length: the focal length went from {old} to {new} mm, and no "
            f"row of the merit sets it. {hold}Tell the user."
        )
    except Exception:  # a report only: it never changes the result of a run
        return None


def _zoom_change_warnings(
    start: tuple[Optic, Zoom], kept: tuple[Optic, Zoom], operands: list[dict[str, Any]]
) -> tuple[str | None, str | None]:
    """Say what a kept zoom run changed at its positions, one line for each kind.

    The growth of the color spread and the move of the focal length are measured
    at each position as for a plain lens. The focal length is looked at where no
    f1 or f2 row stands on the position. A position that cannot be read is left
    out.

    Args:
        start: The lens and table a run began with.
        kept: The lens and table the run keeps.
        operands: The operands, as ``_opt_operands`` returned them.

    Returns:
        The ``lateral_color`` and the ``focal_length`` warning, each None when no
        position has such a change.
    """
    held = {row["position"] for row in operands if row["name"] in ("f1", "f2")}
    grown: list[str] = []
    moved: list[str] = []
    holdable = False
    for index, name in enumerate(kept[1].names):
        try:
            before, after = (position_lens(*zoom, index) for zoom in (start, kept))
            color = _color_growth(before, after)
            focal = None if index in held else _focal_length_move(before, after)
        except Exception:  # a report only: it never changes the result of a run
            continue
        if color is not None:
            old, new, radii = color
            grown.append(
                f"{name} from {old:.3g} to {new:.3g} um, by {radii:.2g} Airy radii"
            )
        if focal is not None:
            old, new, afocal = focal
            holdable = holdable or not afocal
            # adding 0.0 writes a minus zero as 0
            moved.append(f"{name} from {old + 0.0:.4g} to {new + 0.0:.4g} mm")
    color_line = focal_line = None
    if grown:
        where = "this position" if len(grown) == 1 else "these positions"
        color_line = (
            "lateral_color: the largest color spread of the chief ray grew at "
            f"{where}: {'; '.join(grown)}. To hold it, add lateral_color or "
            "rms_wavefront_all rows to the merit. Tell the user."
        )
    if moved:
        hold = (
            "To hold a finite one, give it an f2 row; if the change is wanted, "
            "ignore this. "
            if holdable
            else ""
        )
        focal_line = (
            "focal_length: the focal length moved where no f1 or f2 row sets it: "
            f"{'; '.join(moved)}. {hold}Tell the user."
        )
    return color_line, focal_line


def _stop_warnings(lens: Optic) -> list[str]:
    """Return the stop-rule warnings an edit left behind."""
    return [] if _stop_index(lens) != 1 else [_STOP_ON_SURFACE_1_WARNING]


def _loose_glass_warnings(lens: Optic) -> list[str]:
    """Name the surfaces whose glass Optiland matched loosely.

    Args:
        lens: The lens to look at. It is not changed.

    Returns:
        One ``loose_glass`` warning per such surface between the object and the
        image surface, in surface order. A surface that cannot be checked gives
        none.
    """
    warns = []
    for index in range(1, len(lens.surfaces) - 1):
        try:
            material = lens.surfaces[index].material_post
            if not isinstance(material, Material):
                continue
            # The catalog of the file taken, which for a nested file such as
            # schott/misc/ZERODUR.yml is not the folder it lies in.
            catalog = material.to_dict()["catalog"]
            catalog = catalog or material.material_data.get("catalog_dir") or None
            try:
                Material(
                    material.name,
                    reference=material.reference,
                    catalog=catalog,
                    min_wavelength=material.min_wavelength,
                    max_wavelength=material.max_wavelength,
                    match_policy=MatchPolicy.STRICT,
                )
                continue
            except ValueError:
                pass
            taken = Path(material.filename)
            # A name set_surface takes: the catalog, where the folder may not be.
            shown = material.material_data.get("catalog_dir") or taken.parent.name
            text = (
                f'loose_glass: surface {index}: "{material.name}" is not an exact '
                f'glass name; Optiland took "{taken.stem}" ({shown})'
            )
            with contextlib.suppress(Exception):
                nd = _scalar(material.n(0.5876))
                if math.isfinite(nd):
                    text += f", n_d {nd:.4f}"
            warns.append(f"{text}. Set the glass you mean with set_surface.")
        except Exception:  # noqa: BLE001 - a warning never fails the call
            continue
    return warns


def _rows(surfaces: Any, band: tuple[float, float] | None) -> list[dict[str, Any]]:
    """Check a build_lens table and return the rows ready to apply.

    Args:
        surfaces: The rows the caller gave.
        band: The wavelength band of the lens being built, for ``_material_value``.

    Returns:
        One dict per row with floats for radius, thickness and conic, a
        material object and a bool for is_stop.
    """
    total = len(surfaces) if isinstance(surfaces, list | tuple) else 0
    if not 1 <= total <= _MAX_BUILD_ROWS:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"surfaces must be a list of 1 to {_MAX_BUILD_ROWS} rows, each a "
            f"dict with {', '.join(_ROW_KEYS)}.",
        )
    rows = []
    for i, row in enumerate(surfaces):
        where = f"surfaces[{i}]"
        if not isinstance(row, dict):
            raise refuse(Refusal.BAD_INPUT, f"{where} must be a dict, got {row!r}.")
        unknown = sorted(set(row) - set(_ROW_KEYS), key=str)
        if unknown:
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where} has unknown keys {unknown}; the keys are "
                f"{', '.join(_ROW_KEYS)}.",
            )
        missing = [key for key in _REQUIRED_ROW_KEYS if key not in row]
        if missing:
            raise refuse(Refusal.BAD_INPUT, f"{where} must give {', '.join(missing)}.")
        radius = _length(f"{where}.radius", row["radius"], allow_infinite=True)
        thickness = _length(f"{where}.thickness", row["thickness"])
        conic = _number(f"{where}.conic", row.get("conic", 0.0))
        _check_curvature(radius, conic, where)
        is_stop = row.get("is_stop", False)
        if not isinstance(is_stop, bool):
            raise refuse(Refusal.BAD_INPUT, f"{where}.is_stop must be true or false.")
        rows.append(
            {
                "radius": radius,
                "thickness": thickness,
                "conic": conic,
                "material": _material_value(
                    row["material"], name=f"{where}.material", band=band
                ),
                "is_stop": is_stop,
            }
        )
    if sum(1 for row in rows if row["is_stop"]) > 1:
        raise refuse(
            Refusal.BAD_INPUT,
            "at most one row may set is_stop; the stop is moved, not copied.",
        )
    return rows


def _distribution_version(name: str) -> str | None:
    """Return the installed version of a distribution, or None.

    Args:
        name: The distribution name, as spelled in its installed metadata.

    Returns:
        ``importlib.metadata.version(name)``, or None when no distribution
        of that name is installed or its metadata cannot be read (a damaged
        environment, where reading ``METADATA`` raises ``OSError`` or its
        text fails to decode).
    """
    try:
        return version(name)
    except (PackageNotFoundError, OSError, ValueError):
        return None


def _optiland_commit() -> str | None:
    """Return the source commit optiland was installed from, or None.

    Reads only ``vcs_info.commit_id`` of the installed distribution's
    ``direct_url.json``. Nothing else in that file is used — never its
    ``url``, which can name a path on the machine — and no ``git`` or
    subprocess runs.

    Returns:
        The commit id string, or None when the file is missing, is not
        JSON, or carries no ``vcs_info.commit_id`` string.
    """
    try:
        text = distribution("optiland").read_text("direct_url.json")
        record = json.loads(text)
    except (PackageNotFoundError, OSError, TypeError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    vcs_info = record.get("vcs_info")
    if not isinstance(vcs_info, dict):
        return None
    commit_id = vcs_info.get("commit_id")
    return commit_id if isinstance(commit_id, str) else None


def _lens_name(lens: Optic) -> str | None:
    """Return what a lens calls itself, or None.

    Args:
        lens: The Optic whose ``name`` attribute to read.

    Returns:
        ``lens.name`` when it is a non-empty ``str``; None otherwise.
    """
    name = getattr(lens, "name", None)
    return name if isinstance(name, str) and name else None


def _layout_indices(
    name: str,
    value: Any,
    default_word: str,
    count: int,
    noun: str,
    limit: int,
) -> tuple[int, ...] | None:
    """Check one ``fields``/``wavelengths`` argument of ``render_layout``.

    ``default_word`` is the word that keeps the tool's own default ("all"
    for fields, "primary" for wavelengths); anything else that is not a
    list of integers is ``[bad_input]``, and so are a bool entry, any other
    non-int entry and a repeated index. An empty list, a list of more than
    ``limit`` entries, and an index that does not address one of the lens's
    ``count`` ``noun``s (0-based) are ``[out_of_range]``.

    Args:
        name: The argument's name, as the messages call it.
        value: What the caller gave.
        default_word: The string that means the tool's own default.
        count: How many fields or wavelengths the lens has.
        noun: "field" or "wavelength", for the index message.
        limit: How many indices the caller may list at most.

    Returns:
        The indices as a tuple, or None when the caller gave
        ``default_word``.
    """
    if isinstance(value, str):
        wanted = f"{name} must be {default_word!r} or a list of integers"
        if value != default_word:
            raise refuse(Refusal.BAD_INPUT, f"{wanted}, got {value!r}.")
        return None
    if not isinstance(value, list):
        raise refuse(
            Refusal.BAD_INPUT,
            f"{name} must be {default_word!r} or a list of integers, got {value!r}.",
        )
    checked = [_index(f"{name}[{i}]", v) for i, v in enumerate(value)]
    if len(checked) > limit:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"{name} must list at most {limit} indices, got {len(checked)}.",
        )
    if not checked:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"{name} must not be empty; use {default_word!r} for the tool's "
            "own default.",
        )
    if len(set(checked)) != len(checked):
        raise refuse(
            Refusal.BAD_INPUT,
            f"{name} must not repeat an index, got {value!r}.",
        )
    for index in checked:
        if not 0 <= index < count:
            raise refuse(
                Refusal.OUT_OF_RANGE,
                f"{name} index {index} is not one of the lens's {count} {noun}s.",
            )
    return tuple(checked)


def _layout_int(name: str, value: Any, low: int, high: int) -> int:
    """Check an integer argument of ``render_layout`` against a closed range.

    A ``bool`` is refused with the rest: it would coerce silently to a ray
    count or a picture width.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise refuse(Refusal.BAD_INPUT, f"{name} must be an integer, got {value!r}.")
    if not low <= value <= high:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"{name} must be from {low} to {high}, got {value}.",
        )
    return value


def _has_finite_object(lens: Optic) -> bool:
    """Whether the lens has an object surface at a finite distance."""
    obj = lens.object_surface
    return obj is not None and not obj.is_infinite


def _require_drawable_system(lens: Optic) -> None:
    """Check what a layout draw needs, as :func:`assess._system_from_lens` does.

    The same checks and messages as that function's stop test, its
    aperture/fields/wavelengths block and its primary test — and only those.
    The checks between them refuse, among others, an off-axis field and an
    on-axis-only lens; a picture of such a lens is exactly what
    ``render_layout`` must be able to give.

    Args:
        lens: The lens a layout is about to be drawn from.
    """
    assess.require_stop(lens)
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
    try:
        _ = lens.primary_wavelength  # raises ValueError when none is primary
    except ValueError as exc:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            "no wavelength of the lens is marked primary.",
        ) from exc


def _is_air_gap(lens: Optic, index: int) -> bool:
    """Whether the gap that starts at surface ``index`` is air, as Optiland does.

    Port of the private test in ``optiland/optimization/constraint/physical.py``
    (``_is_air`` and its ``_AIR_INDEX_TOL = 1e-2``; credit: Optiland,
    optiland/optiland 144468dc). The tolerance is Optiland's own, so a gap this
    tool calls air is a gap Optiland gives the air limits to.

    Args:
        lens: The lens the gap belongs to.
        index: The surface whose material on the far side fills the gap.

    Returns:
        True when the index after that surface is within 1e-2 of 1.
    """
    material = lens.surfaces[index].material_post
    index_value = float(np.ravel(be.to_numpy(material.n(lens.primary_wavelength)))[0])
    return abs(index_value - 1.0) < _AIR_INDEX_TOL


def _zoom_positions(
    lens: Optic, positions: Any
) -> tuple[list[str], tuple[int, ...], list[dict[int, float]]]:
    """Check the ``positions`` of set_zoom against the lens.

    Args:
        lens: The lens the positions are for. It is not changed.
        positions: What the caller gave.

    Returns:
        The stripped names, the moving surfaces in ascending order, and one
        ``{surface: gap}`` per position.

    Raises:
        ValueError: ``[bad_input]`` or ``[out_of_range]``, as set_zoom says.
    """
    if not isinstance(positions, list | tuple):
        raise refuse(Refusal.BAD_INPUT, "positions must be a list of positions.")
    low, high = _ZOOM_POSITIONS
    if not low <= len(positions) <= high:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"positions must hold {low} to {high} positions, got {len(positions)}.",
        )
    last = len(lens.surfaces) - 2
    names: list[str] = []
    tables: list[dict[int, float]] = []
    for number, position in enumerate(positions):
        where = f"positions[{number}]"
        if not isinstance(position, dict) or set(position) != {"name", "gaps"}:
            raise refuse(Refusal.BAD_INPUT, f"{where} must have exactly name and gaps.")
        name = position["name"]
        if isinstance(name, str):
            name = name.strip()
        if not isinstance(name, str) or not 1 <= len(name) <= _ZOOM_NAME_LENGTH:
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where}: name must be a text of 1 to {_ZOOM_NAME_LENGTH} characters.",
            )
        if name in names:
            raise refuse(Refusal.BAD_INPUT, f"{where}: the name {name!r} stands twice.")
        gaps = position["gaps"]
        if not isinstance(gaps, dict):
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where}: gaps must map a surface number to a gap in mm.",
            )
        if not _ZOOM_GAPS[0] <= len(gaps) <= _ZOOM_GAPS[1]:
            raise refuse(
                Refusal.OUT_OF_RANGE,
                f"{where}: gaps must name {_ZOOM_GAPS[0]} to {_ZOOM_GAPS[1]} "
                f"surfaces, got {len(gaps)}.",
            )
        table = {}
        for key, value in gaps.items():
            if not isinstance(key, str) or not _SURFACE_KEY_RE.fullmatch(key):
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"{where}: a key of gaps must be a surface number as text, such "
                    f'as "2", got {key!r}.',
                )
            gap = None
            if isinstance(value, numbers.Real) and not isinstance(value, bool):
                with contextlib.suppress(OverflowError):
                    gap = float(value)
            if gap is None or not math.isfinite(gap):
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"{where}: the gap of surface {key[:9]} must be a finite number.",
                )
            # a longer key is past any lens, and int() has a limit of its own
            surface = int(key) if len(key) <= 9 else 0
            if not 1 <= surface <= last:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"{where}: a moving gap is after a surface from 1 to {last}, got "
                    f"{key[:9]}.",
                )
            if gap < 0:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"{where}: the gap of surface {surface} is below 0: {gap!r}.",
                )
            table[surface] = gap
        names.append(name)
        tables.append(table)
    surfaces = tuple(sorted(tables[0]))
    if any(set(table) != set(surfaces) for table in tables):
        raise refuse(
            Refusal.BAD_INPUT, "every position must name the same surfaces in gaps."
        )
    for surface in surfaces:
        if not _is_air_gap(lens, surface):
            raise refuse(
                Refusal.BAD_INPUT,
                f"the gap after surface {surface} is filled with glass; only an air "
                "gap can move.",
            )
        if len({table[surface] for table in tables}) == 1:
            raise refuse(
                Refusal.BAD_INPUT,
                f"the gap after surface {surface} is declared to move but does not: "
                "it is the same at every position.",
            )
    return names, surfaces, tables


@contextlib.contextmanager
def _zoom_errors() -> Iterator[None]:
    """Turn a failure to build a position into its refusal.

    Yields:
        Nothing; the enclosed block runs under this guard.
    """
    with _fail_as("the position could not be built"):
        try:
            yield
        except ZoomGapError as exc:
            raise refuse(
                Refusal.OPTIC_REFUSED,
                str(exc),
                fix="remove the pickup or solve on that gap",
            ) from exc
        except UnsupportedParaxialGeometryError as exc:
            raise refuse(Refusal.UNSUPPORTED_SYSTEM, str(exc)) from exc


def _make_zoom(
    original: Optic, positions: Any
) -> tuple[Optic, Zoom, list[dict[str, Any]], list[str]]:
    """Build the zoom that ``positions`` make of a lens, without storing it.

    Args:
        original: The lens the positions are for. It is not changed.
        positions: The ``positions`` of set_zoom, not null.

    Returns:
        The lens of position 0, a copy; the table; one row per position; and
        the warnings, as set_zoom answers them.

    Raises:
        ValueError: The refusals set_zoom lists for positions that are not null.
    """
    _require_drawable_system(original)
    names, surfaces, tables = _zoom_positions(original, positions)
    note = fold_note(original)
    if note is not None:
        raise refuse(Refusal.UNSUPPORTED_SYSTEM, note, fix=FOLD_FIX)
    zoom = Zoom(tuple(names), surfaces, tuple(tables[1:]))
    warns: list[str] = []
    numbers_of = []
    stop_sizes: list[float | None] = []
    refreshed = True
    with _zoom_errors():
        lens = copy.deepcopy(original)
        for index, (name, gaps) in enumerate(zip(names, tables, strict=True)):
            # position 0 first: the others are copies of its lens
            view = copy.deepcopy(lens) if index else lens
            said: list[str] = []
            apply_gaps(view, gaps, said)
            warns += [f"{name}: {text}" for text in said]
            numbers_of.append(position_numbers(view))
            # a failed refresh leaves the size of the lens it was copied from
            refreshed = refreshed and not said
            stop = view.surfaces[view.surfaces.stop_index]
            stop_sizes.append(_number_or_none(stop.semi_aperture))
        rows = [
            {**row, **found}
            for row, found in zip(zoom_table(lens, zoom), numbers_of, strict=True)
        ]
    first = rows[0]["total_track_mm"]
    moved = []
    for row in rows[1:]:
        track = row["total_track_mm"]
        if None not in (first, track) and abs(track - first) > _TRACK_TOL:
            moved.append(
                f"track_moves: {row['name']}: total_track_mm is {track:.10g}, "
                f"not the {first:.10g} of {names[0]}"
            )
    return (
        lens,
        zoom,
        rows,
        [
            *moved,
            *(_stop_size_warning(names, stop_sizes) if refreshed else []),
            *warns,
            *_stop_warnings(lens),
        ],
    )


def _viewer_table(
    table: Any, lens: Optic, stated: list[Any] | None = None
) -> list[dict[str, Any]] | None:
    """Check the table of positions a viewer's reply carries beside its lens.

    What set_zoom refuses of a well-shaped table is left to :func:`_make_zoom`.

    Args:
        table: The ``zoom`` of the reply; None when the reply has none.
        lens: The lens of the reply, which holds the gaps of the first position.
        stated: When links were taken off the lens, the thickness of every
            surface as the reply gave it; else None.

    Returns:
        One ``{index, name, gaps}`` per position, as describe_lens gives them,
        or None. A first-row gap that is the stated thickness, and no longer
        the lens's, is the lens's here: the rebuild without links takes the gaps
        from the places of the surfaces.

    Raises:
        ValueError: ``[viewer_failed]`` for a table of the wrong shape, or one
            whose first row is not the gaps of the lens.
    """
    if table is None:
        return None
    try:
        if not isinstance(table, dict) or set(table) != {"names", "surfaces", "gaps"}:
            raise ValueError("keys")
        names, surfaces, gaps = table["names"], table["surfaces"], table["gaps"]
        if not all(isinstance(value, list) for value in (names, surfaces, gaps)):
            raise ValueError("lists")
        low, high = _ZOOM_POSITIONS
        if not low <= len(names) <= high or len(set(names)) != len(names):
            raise ValueError("names")
        if not all(isinstance(name, str) and name.strip() for name in names):
            raise ValueError("names")
        if not _ZOOM_GAPS[0] <= len(surfaces) <= _ZOOM_GAPS[1]:
            raise ValueError("surfaces")
        if not all(
            type(s) is int and 1 <= s <= len(lens.surfaces) - 2 for s in surfaces
        ):
            raise ValueError("surfaces")
        if surfaces != sorted(set(surfaces)):
            raise ValueError("surfaces")
        rows = []
        for index, (name, row) in enumerate(zip(names, gaps, strict=True)):
            if not isinstance(row, list) or not all(
                type(gap) in (int, float) and math.isfinite(gap) for gap in row
            ):
                raise ValueError("gaps")
            held = {str(s): float(g) for s, g in zip(surfaces, row, strict=True)}
            rows.append({"index": index, "name": name, "gaps": held})
        for surface, gap in zip(surfaces, gaps[0], strict=True):
            held = _number_or_none(lens.surfaces[surface].thickness)
            if held is None or not math.isfinite(held):
                raise ValueError("first row")  # whatever the reply stated
            if abs(held - gap) <= _EQUAL_GAP_TOL:
                continue
            if stated is None or not (
                abs(_scalar(stated[surface]) - gap) <= _EQUAL_GAP_TOL
            ):
                raise ValueError("first row")
            rows[0]["gaps"][str(surface)] = held
    except Exception as exc:  # noqa: BLE001 - whatever it raises, refuse
        raise refuse(Refusal.VIEWER_FAILED, "the viewer sent a bad reply.") from exc
    return rows


def _renumbered(zoom: Zoom, new: Callable[[int], int]) -> Zoom:
    """Return the table of a zoom under the surface numbers of an edited lens.

    Args:
        zoom: The table before the edit. It is not changed.
        new: The number a surface has after the edit.

    Returns:
        The table with the moving surfaces and the keys of the gaps renumbered.
    """
    return Zoom(
        zoom.names,
        tuple(new(s) for s in zoom.surfaces),
        tuple({new(s): gap for s, gap in row.items()} for row in zoom.gaps),
    )


def _scaled_with_lens(
    original: Optic, lens: Optic, near: bool, by_height: bool
) -> tuple[dict[str, float], str]:
    """Say what scale_lens changed outside the lens.

    Args:
        original: The lens before the scale.
        lens: The scaled lens.
        near: Whether the object is at a finite distance, which is then scaled.
        by_height: Whether the fields are heights, which are then scaled too.
            One of ``near`` and ``by_height`` is true.

    Returns:
        The keys to add to ``changed``, and the warning.
    """
    changed: dict[str, float] = {}
    if near:
        before, after = (_scalar(o.surfaces.get_thickness(0)) for o in (original, lens))
        changed = {"object_distance_mm_before": before, "object_distance_mm": after}
        if not by_height:
            return changed, (
                "object_scaled: the object distance was scaled too: "
                f"{before:.6g} -> {after:.6g} mm. Set the brief's own distance."
            )
    low, high = (_scalar(o.fields.max_field) for o in (original, lens))
    changed.update(field_max_mm_before=low, field_max_mm=high)
    if not near:
        return changed, (
            "field_scaled: the field heights were scaled too: largest field "
            f"{low:.6g} -> {high:.6g} mm. If {low:.6g} mm is the brief's, set the "
            "fields and the aperture again with set_system before you optimize."
        )
    return changed, (
        "object_scaled: the object distance and the field heights were scaled too: "
        f"{before:.6g} -> {after:.6g} mm, largest field {low:.6g} -> {high:.6g} mm. "
        "Set the brief's own distance and fields."
    )


def _scaled_gap_refusal(surface: int) -> ValueError:
    """Return the refusal of a scale that would leave no zoom.

    Args:
        surface: The moving surface whose scaled gap cannot be taken.
    """
    return refuse(
        Refusal.OPTIC_REFUSED,
        f"scaling would leave the gap after surface {surface} not finite or equal "
        "at every position; the handle is unchanged.",
        fix="pass a target efl closer to the lens's current focal length",
    )


def _zoom_rows(lens: Optic, zoom: Zoom) -> list[dict[str, Any]]:
    """Return the ``positions`` of set_zoom for a lens and its table.

    Args:
        lens: The lens of position 0. It is not changed.
        zoom: The table of the other positions.

    Returns:
        One row per position: that of the table and the paraxial numbers.

    Raises:
        ValueError: The refusal of a position that cannot be built.
    """
    with _zoom_errors():
        return [
            {**row, **position_numbers(position_lens(lens, zoom, row["index"]))}
            for row in zoom_table(lens, zoom)
        ]


# the mounting rim of the lens in a .json file of ours, there only with one
_RIM_KEY = "optivibe_rim"


def _rim_value(raw: Any, where: str) -> design_verify.Rim | None:
    """``parse_rim`` with the refusal codes of the tools."""
    try:
        return parse_rim(raw, where)
    except RimRangeError as exc:
        raise refuse(Refusal.OUT_OF_RANGE, f"{exc}.") from exc
    except ValueError as exc:
        raise refuse(
            Refusal.BAD_INPUT,
            f"{exc}.",
            fix='give {"margin_mm": ..., "ratio": ...}, one or both',
        ) from exc


def _new_rim(
    raw: Any, held: design_verify.Rim | None, where: str
) -> design_verify.Rim | None:
    """The rim a lens has after a call that gave ``raw``; "none" takes it off."""
    if raw is None:
        return held
    return None if raw == "none" else _rim_value(raw, where)


def _refuse_rim_on_mirrors(lens: Optic) -> None:
    """Refuse a rim for a lens with a mirror."""
    if design_verify._reflective(lens):
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            "a rim is for lenses without mirrors; take the rim off.",
            fix='leave rim out, or give "none"',
        )


def _file_rim(file: Path) -> design_verify.Rim | None:
    """The rim a ``.json`` lens file holds, refused when it is broken.

    A file that cannot be read as JSON gives None: the loader then says what is
    wrong with it.
    """
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    return _rim_value(data.get(_RIM_KEY), _RIM_KEY)


def _tell_rim(result: dict[str, Any], rim: design_verify.Rim | None) -> None:
    """Put ``rim`` into an answer about a lens that has one."""
    if rim is not None:
        result["rim"] = rim.to_dict()


def _with_rim(data: dict[str, Any], rim: design_verify.Rim | None) -> dict[str, Any]:
    """The data of a lens file, with the rim of the lens when it has one."""
    return data if rim is None else {**data, _RIM_KEY: rim.to_dict()}


def _written(lens: Optic, rim: design_verify.Rim | None) -> Any:
    """What Optiland's JSON writer is given for a lens and its rim."""
    return lens if rim is None else _Document(_with_rim(lens.to_dict(), rim))


class _Document:
    """What Optiland's JSON writer takes: an object with a ``to_dict``."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def to_dict(self) -> dict[str, Any]:
        """Return the data of the file."""
        return self._data


def _zoom_document(
    lens: Optic, zoom: Zoom, rim: design_verify.Rim | None = None
) -> _Document:
    """Build the file of a zoom: the position lenses, without links.

    Args:
        lens: The lens of position 0. It is not changed.
        zoom: The table of the other positions.
        rim: The lens's mounting rim, else None.

    Returns:
        MultiConfiguration's dictionary of the position lenses, plus the key
        ``optivibe_zoom`` with the names and the moving surfaces, and
        ``optivibe_rim`` when the lens has a rim.

    Raises:
        ValueError: The refusal of a position that cannot be built.
    """
    with _zoom_errors():
        views = [position_lens(lens, zoom, i) for i in range(len(zoom.names))]
        # the lenses are stored without links: each position holds its own values
        multi = MultiConfiguration(views[0])
        multi.configurations.extend(views[1:])
        data = multi.to_dict()
    data["optivibe_zoom"] = {
        "names": list(zoom.names),
        "surfaces": list(zoom.surfaces),
    }
    return _Document(_with_rim(data, rim))


def _check_written_zoom(path: str, lens: Optic, zoom: Zoom) -> None:
    """Read a written zoom file as load_lens does and compare it with the session.

    Args:
        path: The file just written.
        lens: The session's lens of position 0. It is not changed.
        zoom: The session's table.

    Raises:
        ZoomFileError: When the file cannot be read, or holds another zoom.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        first, positions = read_zoom(data)
        first, found, _, _ = _make_zoom(first, positions)
        check_zoom(data, first, found)
        if (found.names, found.surfaces) != (zoom.names, zoom.surfaces):
            raise ZoomFileError("its names or moving surfaces are not the lens's")
        for want, got in zip(
            zoom_table(lens, zoom), zoom_table(first, found), strict=True
        ):
            for surface, gap in want["gaps"].items():
                if not abs(got["gaps"][surface] - gap) <= 1e-9:
                    raise ZoomFileError(
                        f"the gap after surface {surface} at {want['name']} is not "
                        "the lens's"
                    )
        # last: the whole file, for a value that is wrong at every position alike
        check_zoom(data, lens, zoom, reason="is not the lens in the session")
    except ZoomFileError:
        raise
    except Exception as exc:
        raise ZoomFileError(str(exc) or type(exc).__name__) from exc


class _ZmxPlacesError(Exception):
    """A .zmx file does not, or may not, hold the surfaces where the lens has them.

    Args:
        message: What differs, or why the two could not be compared.
        fix: What to do instead.
    """

    def __init__(self, message: str, fix: str) -> None:
        super().__init__(message)
        self.fix = fix


def _check_written_zemax(path: str, lens: Optic) -> None:
    """Read a written .zmx back and compare where its surfaces stand.

    A straight lens with finite places is not read back.

    Args:
        path: The file just written.
        lens: The session's lens. It is not changed.

    Raises:
        _ZmxPlacesError: When a surface of the file stands elsewhere or is turned
            another way, or when the two cannot be compared.
    """
    surfaces = lens.surfaces.surfaces
    straight = True
    for k, surface in enumerate(surfaces):
        cs = surface.geometry.cs
        z = _scalar(cs.z)
        straight &= (
            cs.reference_cs is None
            and all(_scalar(v) == 0 for v in (cs.x, cs.y, cs.rx, cs.ry, cs.rz))
            and (math.isfinite(z) or (k == 0 and z == -math.inf))
        )
    if straight:
        return

    def unchecked(reason: str, fix: str | None = None) -> _ZmxPlacesError:
        return _ZmxPlacesError(
            f"a .zmx file of this lens could not be checked ({reason}), and "
            "Optiland's Zemax writer can misplace surfaces of a lens with tilted, "
            "folded or decentered surfaces",
            fix
            or "save as .json, and tell the user that a .zmx of this lens could "
            "not be confirmed",
        )

    def at(place: np.ndarray) -> str:
        x, y, z = (
            f"{round(v, 9) + 0.0:.8g}".replace("-inf", "-infinity") for v in place
        )
        return f"x = {x}, y = {y}, z = {z}"

    def frames(which: str, optic: Optic) -> list[tuple[np.ndarray, np.ndarray]]:
        found = []
        for k, surface in enumerate(optic.surfaces.surfaces):
            cs = surface.geometry.cs
            place = np.array([_scalar(v) for v in cs.position_in_gcs])
            axes = be.to_numpy(cs.get_effective_transform()[1])
            axes = np.asarray(axes, float).reshape(3, 3)
            finite = np.isfinite(place)
            finite[2] |= k == 0 and place[2] == -math.inf
            if not (finite.all() and np.isfinite(axes).all()):
                raise unchecked(
                    f"surface {k} of the {which} has a place or tilt that is "
                    "not a finite number",
                    "give that surface finite numbers, then save again"
                    if which == "lens"
                    else None,
                )
            found.append((place, axes))
        # z from surface 1: the reader may put z = 0 elsewhere
        origin = np.array([0.0, 0.0, found[1][0][2]])
        return [(place - origin, axes) for place, axes in found]

    try:
        count = len(surfaces)
        if count < 2:
            raise unchecked("it has fewer than 2 surfaces")
        # before the reading: a reader that fails must not hide a bad lens
        mine = frames("lens", lens)
        # what the reader warns is about reading, not about the file
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            back = fileio.load_zemax_file(path)
        found = len(back.surfaces.surfaces)
        if found != count:
            raise unchecked(f"it reads back with {found} surfaces, not {count}")
        theirs = frames("file", back)
        for k in [*range(1, count), 0]:
            (want, axes), (got, turned) = mine[k], theirs[k]
            near = 1e-6 * max(1.0, *np.abs(want[np.isfinite(want)]))
            if not np.isclose(got, want, rtol=0.0, atol=near).all():
                what = f"stand at {at(got)} mm (z from surface 1), not at {at(want)}"
            elif np.abs(turned - axes).max() > 1e-6:
                what = "be turned another way"
            else:
                continue
            raise _ZmxPlacesError(
                "a .zmx file of this lens would hold another lens: surface "
                f"{k} would {what}: Optiland's Zemax writer misplaces surfaces of "
                "a lens with tilts or folds",
                "save as .json, and tell the user that Optiland cannot write this "
                "lens correctly as .zmx",
            )
    except _ZmxPlacesError:
        raise
    except Exception as exc:
        raise unchecked((str(exc) or type(exc).__name__)[:150]) from exc


def _json_without_links(file: Path) -> tuple[Optic, list[str]] | None:
    """Return the lens of a .json file that holds links, rebuilt without them.

    Args:
        file: A ``.json`` file inside the root.

    Returns:
        The lens and the text of each link; None for a file without links, and
        for one that cannot be read or rebuilt here, which Optiland's loader
        then reads or refuses as it does.
    """
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        if not links.has_links(data):
            return None
        return links.lens_without_links(data)
    except Exception:  # noqa: BLE001 - Optiland's loader then says what is wrong
        return None


def _links_fixed(texts: list[str], where: str, kept: str) -> str:
    """Return the warning of a lens whose links were taken off.

    Args:
        texts: One text per link.
        where: Where the lens came from, "the file", "the first position of
            the file", "the window" or "the sample".
        kept: The sentence that says where the links still are.
    """
    listed = "; ".join(texts[:8])
    if len(texts) > 8:
        listed += f"; and {len(texts) - 8} more"
    return (
        f"links_fixed: {listed}. These links are taken off here and every value "
        f"stays as it is in {where}, so a later edit or optimize does not move the "
        f"linked values along. {kept} Tell the user."
    )


def _zmx_glasses(file: Path, first: str) -> tuple[list[str], list[str]]:
    """List the glasses of a .zmx file that its catalogs do not have.

    A help for the refusal of a file that Optiland's reader has already refused:
    the list is made from the file's text and can differ from the reader's own
    for a file written by hand.

    Args:
        file: The ``.zmx`` file.
        first: The glass the reader refused.

    Returns:
        The missing glasses, ``first`` in front and then each once in file
        order, and the catalog names on the GCAT line as written there.
        ``[first]`` alone when the file or a catalog cannot be read.
    """
    catalogs: list[str] = []
    try:
        raw = file.read_bytes()
        if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
            text = raw.decode("utf-16")
        else:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("latin-1")
        surfaces: list[dict[str, list[str]]] = []
        for line in text.splitlines():
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] == "SURF":
                surfaces.append({})
            elif tokens[0] == "GCAT":
                catalogs = tokens[1:]
            elif surfaces and tokens[0] == "GLAS":
                surfaces[-1].setdefault("GLAS", tokens)
            elif surfaces and tokens[0] == "HIDE" and tokens[6:7] == ["1"]:
                surfaces[-1]["HIDE"] = tokens

        folders = agf_search_dirs()
        # per catalog: the lower-case names of its AGF file, None without one
        files: dict[str, set[str] | None] = {}

        def listed(name: str) -> bool:
            for catalog in (written.lower() for written in catalogs):
                if catalog not in files:
                    path = find_agf_catalog(catalog, folders)
                    files[catalog] = (
                        None
                        if path is None
                        else {glass.lower() for glass in read_agf(path)}
                    )
                if files[catalog] is not None:
                    if name.lower() in files[catalog]:
                        return True
                    continue
                try:
                    Material(
                        name,
                        reference=catalog,
                        catalog=catalog,
                        match_policy=MatchPolicy.STRICT,
                    )
                except ValueError:
                    continue
                return True
            return False

        def has_own_values(tokens: list[str]) -> bool:
            try:
                nd, vd = (float(value.replace(",", ".")) for value in tokens[4:6])
            except ValueError:
                return False
            return nd > 1.0 and (nd, vd) != _ZMX_PLACEHOLDER

        missing = [first]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for surface in surfaces:
                tokens = surface.get("GLAS", [])
                if "HIDE" in surface or len(tokens) < 2:
                    continue
                name = tokens[1]
                if (
                    name in missing
                    or name.upper() == "MIRROR"
                    or name == "___BLANK"
                    or tokens[2:3] == ["1"]
                    or _MIL_NUMBER_RE.fullmatch(name)
                    or has_own_values(tokens)
                    or listed(name)
                ):
                    continue
                missing.append(name)
    except (OSError, ValueError, IndexError):
        return [first], catalogs
    return missing, catalogs


def _zoom_file_data(file: Path) -> Any:
    """Return the data of ``file`` when it is a zoom file, else None.

    A file that cannot be read as JSON gives None too: Optiland's loader then
    says what is wrong with it.
    """
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) and "configurations" in data else None


class _NotTaken(Exception):
    """Why the window's table of positions is not taken; the message says it."""


def _window_zoom(
    file: Path,
) -> tuple[tuple[Optic, Zoom, list[str], list[str]] | None, list[str]]:
    """Read the table of positions a .json file carries in its ``gui`` part.

    Args:
        file: A ``.json`` file inside the root. It is only read.

    Returns:
        The zoom when the table is taken, as :func:`_table_zoom` returns it, else
        None; and the ``zoom_not_taken`` warning of a table that is not taken.
        A file without a table gives None and no warning.
    """
    try:
        gui = json.loads(file.read_text(encoding="utf-8"))["gui"]
    except (OSError, ValueError, RecursionError, KeyError, TypeError):
        return None, []
    if not isinstance(gui, dict):
        return None, []
    theirs, ours = (
        section
        if isinstance(section, dict) and any(key != "schema" for key in section)
        else None
        for section in (gui.get("configurations"), gui.get("multi_configuration"))
    )
    if theirs is not None:
        listed = theirs.get("configurations")
        reason = "it is Optiland's own table, which this server does not read"
    elif ours is not None:
        listed = ours.get("names")
        try:
            return _table_zoom(file, ours), []
        except _NotTaken as exc:
            reason = str(exc).split(" Fix: ")[0][:200]
        except Exception:  # noqa: BLE001 - whatever else is wrong with the table
            reason = "it cannot be read"
    else:
        return None, []
    count = f"{len(listed)} " if isinstance(listed, list) and len(listed) > 1 else ""
    return None, [
        f"zoom_not_taken: the file holds a table of {count}positions, and only the "
        f"lens it stands at was loaded ({reason}). Saving over the file loses the "
        "other positions. Tell the user."
    ]


def _table_zoom(
    file: Path, section: dict[str, Any]
) -> tuple[Optic, Zoom, list[str], list[str]]:
    """Make the zoom of the window's table of positions, or say why not.

    Args:
        file: The file of the table.
        section: Its ``gui.multi_configuration``.

    Returns:
        The lens of the first position, the table, the warnings of set_zoom, and
        one text per link taken off the lens.

    Raises:
        _NotTaken: With the reason, when a check fails; any other error means
            that the table cannot be read.
    """
    schema, fits = section.get("schema"), section.get("fits")
    if type(schema) is int and schema > 1:
        raise _NotTaken("it comes from a newer version")
    if type(schema) is not int or schema != 1:
        raise _NotTaken("it cannot be read")
    if fits is False:
        raise _NotTaken("the surfaces were changed after it was made")
    if fits is not True:
        raise _NotTaken("it cannot be read")
    values = section["names"], section["surfaces"], section["gaps"]
    try:
        table = ConfigurationTable(*values)
    except ValueError as exc:
        raise _NotTaken(str(exc)) from exc
    active = section.get("active")
    if type(active) is not int or not 0 <= active < len(table.names):
        raise _NotTaken("it cannot be read")
    lens = load_optiland_file(str(file))
    links.name_ideal_lenses(lens)
    links.gaps_from_positions(lens)
    if table.surfaces[-1] > len(lens.surfaces) - 2:
        raise _NotTaken("every surface must lie between object and image")
    rows = [dict(zip(table.surfaces, row, strict=True)) for row in table.gaps]

    def off(view: Optic, row: dict[int, float]) -> list[int]:
        return [
            surface
            for surface, gap in row.items()
            if not abs(_scalar(view.surfaces[surface].thickness) - gap)
            <= _EQUAL_GAP_TOL
        ]

    if off(lens, rows[active]):
        raise _NotTaken("its gaps are not those of the lens")
    texts: list[str] = []
    if links.has_links(lens.to_dict()):
        # A link may move a gap of the table at one position only, and a height
        # solve shows its gap only once it is off: every row is tried.
        bare = []
        for position, row in enumerate(rows):
            view = copy.deepcopy(lens)
            try:
                apply_gaps(view, row, [])
            except ZoomGapError as exc:
                raise _NotTaken(str(exc)) from exc
            view, said = links.lens_without_links(view.to_dict())
            if wrong := off(view, row):
                raise _NotTaken(
                    f"the gap after surface {wrong[0]} does not hold at position "
                    f"{position}"
                )
            bare.append((view, said))
        lens, texts = bare[0]
    positions = [
        {"name": name, "gaps": {str(surface): gap for surface, gap in row.items()}}
        for name, row in zip(table.names, rows, strict=True)
    ]
    try:
        lens, zoom, _, warns = _make_zoom(lens, positions)
    except ValueError as exc:
        raise _NotTaken(str(exc)) from exc
    return lens, zoom, warns, texts


def _one_name(
    where: str, given: dict[Any, Any], key: str, other: str
) -> dict[Any, Any]:
    """Take the value given under a second name of a key.

    Args:
        where: What the dict is called in a refusal.
        given: The caller's dict; it is not changed.
        key: The key the tool knows.
        other: Its second name.

    Returns:
        ``given`` itself without ``other``, else a copy with that value under
        ``key``. A value of None under ``other`` is dropped.

    Raises:
        ValueError: ``[bad_input]`` when both names hold a value.
    """
    if other not in given:
        return given
    if given[other] is not None and given.get(key) is not None:
        raise refuse(
            Refusal.BAD_INPUT,
            f"{where} gives both {key} and {other}.",
            fix=f"give {key} only",
        )
    renamed = dict(given)
    value = renamed.pop(other)
    if value is not None:
        renamed[key] = value
    return renamed


def _opt_variables(
    lens: Optic, variables: Any, zoom: Zoom | None = None
) -> list[dict[str, Any]]:
    """Check the ``variables`` of ``optimize`` and return them ready to add.

    Args:
        lens: The session's lens, whose surface count bounds ``surface``.
        variables: What the caller gave: 1 to 60 dicts with ``type``,
            ``surface`` and the optional ``coeff``, ``min``, ``max`` and, on a
            zoom, ``position``. ``surface_number`` counts as ``surface``.
        zoom: The table of a zoom, or None for a plain lens.

    Returns:
        One dict per variable with ``type``, ``surface``, ``coeff`` (None unless
        this is an ``asphere_coeff``), ``min``, ``max`` and ``position`` (None
        when omitted).

    Raises:
        ValueError: ``[out_of_range]`` for the list length, a ``surface``
            outside 1..N-2, a negative ``coeff``, or an ``asphere_coeff``
            whose ``coeff`` is 0 or past the surface's list;
            ``[optic_refused]`` for an ``asphere_coeff`` on a surface that is
            not an even asphere and for a ``radius`` on a surface that is flat
            or has |radius| of 1e6 mm or more; ``[unknown_name]`` for a
            ``type`` outside the five; ``[bad_input]`` for anything else,
            including a ``position`` on a plain lens or on a variable that is no
            moving gap, a repeated (type, surface, coeff) at one position,
            ``radius`` with ``reciprocal_radius`` on one surface,
            ``reciprocal_radius`` on a radius of 0, and either of the two on an
            even asphere with an r^2 term.
    """
    if (
        not isinstance(variables, list | tuple)
        or not 1 <= len(variables) <= _MAX_OPT_VARIABLES
    ):
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"variables must be a list of 1 to {_MAX_OPT_VARIABLES} dicts, each "
            f"with {', '.join(_VARIABLE_KEYS)}.",
        )
    total = len(lens.surfaces)
    seen: set[tuple[Any, ...]] = set()
    rows: list[dict[str, Any]] = []
    flat: list[int] = []
    for i, row in enumerate(variables):
        where = f"variables[{i}]"
        if not isinstance(row, dict):
            raise refuse(Refusal.BAD_INPUT, f"{where} must be a dict, got {row!r}.")
        row = _one_name(where, row, "surface", "surface_number")
        unknown = sorted(set(row) - {*_VARIABLE_KEYS, "position"}, key=str)
        if unknown:
            keys = (*_VARIABLE_KEYS, *(() if zoom is None else ("position",)))
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where} has unknown keys {unknown}; the keys are {', '.join(keys)}.",
            )
        missing = [key for key in ("type", "surface") if row.get(key) is None]
        if missing:
            raise refuse(Refusal.BAD_INPUT, f"{where} must give {', '.join(missing)}.")
        kind = row["type"]
        _named(f"{where}.type", kind, _VARIABLE_TYPES)
        surface = _index(f"{where}.surface", row["surface"])
        if not 1 <= surface <= total - 2:
            raise refuse(
                Refusal.OUT_OF_RANGE,
                f"{where}.surface must be between 1 and {total - 2}, the surfaces "
                f"between the object at 0 and the image at {total - 1}, got "
                f"{surface}.",
            )
        coeff = row.get("coeff")
        if kind == "asphere_coeff":
            if coeff is None:
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"{where} must give coeff, the number of the aspheric term, "
                    "for an asphere_coeff variable.",
                )
            coeff = _index(f"{where}.coeff", coeff)
            if coeff < 0:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"{where}.coeff must be 1 or more, got {coeff}.",
                )
        elif coeff is not None:
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where} must not give coeff: only an asphere_coeff variable has "
                f"a term number, got {coeff!r}.",
                fix="drop coeff, or ask for an asphere_coeff variable",
            )
        low = None if row.get("min") is None else _number(f"{where}.min", row["min"])
        high = None if row.get("max") is None else _number(f"{where}.max", row["max"])
        if low is not None and high is not None and not low < high:
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where}.min must be less than {where}.max, got {low} and {high}.",
            )
        position = _row_position(where, row.get("position"), zoom)
        moving = zoom is not None and kind == "thickness" and surface in zoom.surfaces
        if position is not None and not moving:
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where}.position is only for a gap that moves; surface {surface} "
                "is shared by all positions.",
                fix="leave position out",
            )
        keys_of_row = {
            (kind, surface, coeff, place)
            for place in _variable_places(kind, surface, position, zoom)
        }
        if keys_of_row & seen:
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where} repeats the variable of type {kind!r} on surface "
                f"{surface}"
                + (f", coeff {coeff}" if coeff is not None else "")
                + "; a variable is added once.",
            )
        seen |= keys_of_row
        geometry = lens.surfaces[surface].geometry
        if kind in ("radius", "reciprocal_radius"):
            other = "reciprocal_radius" if kind == "radius" else "radius"
            if (other, surface, None, None) in seen:
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"{where}: surface {surface} has both a radius and a "
                    "reciprocal_radius variable; they are the same curvature.",
                    fix="keep one of the two",
                )
            radius = getattr(geometry, "radius", None)
            if kind == "reciprocal_radius" and _number_or_none(radius) == 0:
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"{where}: surface {surface} has radius 0, which has no "
                    "reciprocal.",
                    fix="give the surface a radius with set_surface first",
                )
            if _r2_term(geometry) != 0:
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"{where}: surface {surface} has an r^2 aspheric term, so a "
                    f"{kind} variable and its bounds would not be the real "
                    "curvature.",
                    fix="leave the curvature of this surface fixed",
                )
            size = _number_or_none(radius)
            if kind == "radius" and size is not None and abs(size) >= _WEAKEST_RADIUS:
                flat.append(surface)
        elif kind == "asphere_coeff":
            if type(geometry) is not EvenAsphere:
                raise refuse(
                    Refusal.OPTIC_REFUSED,
                    f"{where}: surface {surface} is not an even asphere.",
                    fix="make it aspheric with set_asphere first; zeros are allowed",
                )
            if coeff == 0:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"{where}.coeff 0 is the r^2 term, which is curvature.",
                    fix="use a radius or reciprocal_radius variable",
                )
            if coeff >= len(geometry.coefficients):
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"{where}.coeff {coeff} is past the terms of surface {surface}.",
                    fix="give set_asphere that many terms first",
                )
        rows.append(
            {
                "type": kind,
                "surface": surface,
                "coeff": coeff,
                "min": low,
                "max": high,
                "position": position,
            }
        )
    # After the loop, so that what a row is refused for by itself comes first.
    # optic_refused, not bad_input: a surface can become this weak inside a ramp,
    # which takes it as a refused step and keeps the apertures it has reached.
    if flat:
        raise refuse(
            Refusal.OPTIC_REFUSED,
            f"a radius variable on surface {', '.join(map(str, sorted(flat)))}: "
            "flat, or too weak for a radius variable.",
            fix="leave it out if the surface is to stay flat, or use type "
            "reciprocal_radius there, whose min and max are in 1/mm, not in mm",
        )
    return rows


def _opt_operands(
    lens: Optic, operands: Any, zoom: Zoom | None = None
) -> list[dict[str, Any]]:
    """Check the ``operands`` of ``optimize`` and return them ready to add.

    Args:
        lens: The session's lens, bound as the operand's ``optic``.
        operands: What the caller gave: 1 to 200 dicts, each with ``name``,
            the optional ``weight``, ``target``, ``min`` and ``max``, and any
            further key taken as an input of that operand, except ``position``,
            which on a zoom says at which position the row stands.
        zoom: The table of a zoom, or None for a plain lens.

    Returns:
        One dict per operand with ``name``, ``weight``, ``target``, ``min``,
        ``max``, ``inputs`` and ``position`` (None when omitted).

    Raises:
        ValueError: ``[out_of_range]`` for the list length, a non-positive
            ``weight`` or a non-finite number; ``[unknown_name]`` for an operand
            Optiland does not know, listing the close names or all of them;
            ``[bad_input]`` for anything else, including a non-string ``name``,
            ``optic`` among the inputs in any form, ``target`` together with
            ``min``/``max``, neither of them, ``min`` above ``max``, inputs
            the operand needs and did not get, inputs it does not take, given
            as null or not, a ``position`` on a plain lens, and on a zoom an
            ``f1`` or ``f2`` without one.
    """
    if (
        not isinstance(operands, list | tuple)
        or not 1 <= len(operands) <= _MAX_OPT_OPERANDS
    ):
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"operands must be a list of 1 to {_MAX_OPT_OPERANDS} dicts, each with "
            "a name, its inputs and optionally weight, target, min and max.",
        )
    rows: list[dict[str, Any]] = []
    for i, row in enumerate(operands):
        where = f"operands[{i}]"
        if not isinstance(row, dict):
            raise refuse(Refusal.BAD_INPUT, f"{where} must be a dict, got {row!r}.")
        name = row.get("name")
        if name is None:
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where} must give a name, one of Optiland's operands such as "
                "'rms_spot_size'.",
                fix="Operands take name; type is for variables."
                if "type" in row
                else None,
            )
        if not isinstance(name, str):
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where}.name must be a string, got {name!r}.",
            )
        if name not in operand_registry:
            hint = did_you_mean(str(name), operand_registry)
            if not hint:
                names = ", ".join(sorted(operand_registry))
                hint = f" Available: {names}."
            raise refuse(Refusal.UNKNOWN_NAME, f"Unknown operand {name!r}.{hint}")
        weight = 1.0
        if row.get("weight") is not None:
            weight = _number(f"{where}.weight", row["weight"], positive=True)
        target = None
        if row.get("target") is not None:
            target = _number(f"{where}.target", row["target"])
        low = None
        if row.get("min") is not None:
            low = _number(f"{where}.min", row["min"])
        high = None
        if row.get("max") is not None:
            high = _number(f"{where}.max", row["max"])
        if target is not None and (low is not None or high is not None):
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where} must give target or min/max, not both: an operand is "
                "either an equality or an inequality.",
            )
        if target is None and low is None and high is None:
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where} must give target, or at least one of min and max.",
            )
        if low is not None and high is not None and low > high:
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where}.min must be at most {where}.max, got {low} and {high}.",
            )
        if "optic" in row:
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where} must not give optic: the tool binds the lens under the "
                "handle itself.",
                fix="drop optic from the operand's inputs",
            )
        position = _row_position(where, row.get("position"), zoom)
        if position is None and zoom is not None and name in ("f1", "f2"):
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where} must give position: each position of a zoom has its own "
                "focal length.",
                fix="give one row per position, each with its position and target",
            )
        signature = inspect.signature(operand_registry.get(name))
        params = signature.parameters.values()
        keyword_kinds = (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        takes = {
            p.name: p for p in params if p.kind in keyword_kinds and p.name != "optic"
        }
        variadic = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
        # A key given as null counts as omitted, but only for a key
        # the operand function takes; a key it does not take is refused even
        # when its value is null.
        inputs = {
            key: value
            for key, value in row.items()
            if key not in (*_OPERAND_KEYS, "position")
            and not (value is None and (variadic or key in takes))
        }
        # All at once: a bind names only the first input that is missing.
        missing = [
            key
            for key, p in takes.items()
            if p.default is p.empty and key not in inputs
        ]
        unknown = [] if variadic else [str(k) for k in inputs if k not in takes]
        said = []
        if missing:
            said.append(
                f"{where} must give {', '.join(missing)} for the operand {name!r}."
            )
        if unknown:
            known = f"it takes {', '.join(takes)}" if takes else "it takes no inputs"
            said.append(
                f"{where}: {name!r} does not take {', '.join(unknown)}; {known}."
            )
        if said:
            raise refuse(
                Refusal.BAD_INPUT,
                " ".join(said),
                fix="give the inputs in the row itself, beside name"
                if "input_data" in unknown and takes
                else "check the operand's inputs against its name and call again",
            )
        try:
            signature.bind(lens, **inputs)
        except TypeError as exc:
            raise refuse(
                Refusal.BAD_INPUT,
                f"{where} cannot be evaluated as a {name!r} operand: {exc}",
                fix="check the operand's inputs against its name and call again",
            ) from exc
        rows.append(
            {
                "name": name,
                "weight": weight,
                "target": target,
                "min": low,
                "max": high,
                "inputs": inputs,
                "position": position,
            }
        )
    return rows


def _refuse_heavy_rows(rows: list[dict[str, Any]]) -> None:
    """Refuse a row of ``optimize`` with a weight over 3.

    Args:
        rows: The operands, as ``_opt_operands`` returned them.

    Raises:
        ValueError: ``[out_of_range]`` for the first row over the limit whose
            operand is not one of the rows in very small units.
    """
    for i, row in enumerate(rows):
        weight = row["weight"]
        if weight <= _MAX_OPT_WEIGHT or row["name"] in _UNIT_ROWS:
            continue
        shown = f"{weight:g}"
        if shown == "3":
            shown = repr(weight)
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"operands[{i}], {row['name']}, has weight {shown}; it takes at most 3. "
            "The merit adds up (weight x error)^2, so a heavy row leaves the image "
            "no room.",
            fix="work around 1 and lower what matters less; if the target still "
            "misses, go back to the last good lens and change something else: "
            "variables, a glass, an element, the start",
        )


def _opt_default_merit(
    default_merit: Any, zoom: Zoom | None = None
) -> dict[str, Any] | None:
    """Check the ``default_merit`` of ``optimize`` and return it ready to add.

    Args:
        default_merit: None (no default merit), or a dict with ``kind``
            ("spot" or "wavefront") and the optional ``rings`` (int 1 to 10),
            ``arms`` (int 3 to 36) and ``weight`` (number greater than 0); an
            optional key given as null counts as omitted. On a zoom also
            ``position_weights``, a list of one number greater than 0 per
            position.
        zoom: The table of a zoom, or None for a plain lens.

    Returns:
        None, or a dict with ``kind``, ``rings``, ``arms`` and ``weight``
        filled in with this tool's defaults, and on a zoom
        ``position_weights``.

    Raises:
        ValueError: ``[bad_input]`` for a value that is not a dict, unknown
            keys, a missing, null or non-string ``kind``, a non-integer
            ``rings``/``arms`` or a non-number ``weight``; ``[out_of_range]``
            for ``rings``/``arms`` outside their bound, a non-finite value and
            a ``weight`` not greater than 0; ``[unknown_name]`` for a string
            ``kind`` outside the two, listing both.
    """
    if default_merit is None:
        return None
    if not isinstance(default_merit, dict):
        raise refuse(
            Refusal.BAD_INPUT,
            "default_merit must be null or a dict with kind and optionally "
            f"rings, arms and weight, got {default_merit!r}.",
        )
    unknown = sorted(
        set(default_merit) - {*_DEFAULT_MERIT_KEYS, "position_weights"}, key=str
    )
    if unknown:
        keys = (
            *_DEFAULT_MERIT_KEYS,
            *(() if zoom is None else ("position_weights",)),
        )
        raise refuse(
            Refusal.BAD_INPUT,
            f"default_merit has unknown keys {unknown}; the keys are "
            f"{', '.join(keys)}.",
        )
    kind = default_merit.get("kind")
    if kind is None:
        raise refuse(
            Refusal.BAD_INPUT,
            f"default_merit must give kind, one of {', '.join(_DEFAULT_MERIT_KINDS)}.",
            fix='give kind as "spot" or "wavefront"',
        )
    if not isinstance(kind, str):
        raise refuse(
            Refusal.BAD_INPUT, f"default_merit.kind must be a string, got {kind!r}."
        )
    _named("default_merit.kind", kind, _DEFAULT_MERIT_KINDS)
    rings = default_merit.get("rings")
    rings = (
        _DEFAULT_MERIT_RINGS
        if rings is None
        else _layout_int("default_merit.rings", rings, *_DEFAULT_MERIT_RINGS_RANGE)
    )
    arms = default_merit.get("arms")
    arms = (
        _DEFAULT_MERIT_ARMS
        if arms is None
        else _layout_int("default_merit.arms", arms, *_DEFAULT_MERIT_ARMS_RANGE)
    )
    weight = default_merit.get("weight")
    weight = (
        _DEFAULT_MERIT_WEIGHT
        if weight is None
        else _number("default_merit.weight", weight, positive=True)
    )
    result = {"kind": kind, "rings": rings, "arms": arms, "weight": weight}
    shares = default_merit.get("position_weights")
    if zoom is None:
        if shares is not None:
            raise refuse(
                Refusal.BAD_INPUT,
                "default_merit.position_weights is only for a zoom lens, and this "
                "lens is no zoom.",
                fix="leave position_weights out",
            )
        return result
    count = len(zoom.names)
    if shares is None:
        shares = [1.0] * count
    if not isinstance(shares, list | tuple) or len(shares) != count:
        raise refuse(
            Refusal.BAD_INPUT,
            f"default_merit.position_weights must be a list of {count} numbers, "
            f"one per position, got {shares!r}.",
        )
    for i, share in enumerate(shares):
        if isinstance(share, bool) or not isinstance(share, numbers.Real):
            raise refuse(
                Refusal.BAD_INPUT,
                f"default_merit.position_weights[{i}] must be a number, got {share!r}.",
            )
    result["position_weights"] = [
        _number(f"default_merit.position_weights[{i}]", share, positive=True)
        for i, share in enumerate(shares)
    ]
    return result


def _variable_entry(row: dict[str, Any]) -> dict[str, Any]:
    """One row of ``_opt_variables`` as a ``setup`` carries it to the window."""
    entry = {"type": row["type"], "surface_number": row["surface"]}
    for key, name in (
        ("coeff", "coeff_number"),
        ("min", "min_val"),
        ("max", "max_val"),
    ):
        if row[key] is not None:
            entry[name] = row[key]
    return entry


def _operand_entry(operand: Any) -> dict[str, Any]:
    """One operand of a problem as a ``setup`` carries it to the window."""
    entry = {
        "type": operand.operand_type,
        "weight": operand.weight,
        "input_data": {k: v for k, v in operand.input_data.items() if k != "optic"},
    }
    for name in ("target", "min_val", "max_val"):
        if getattr(operand, name) is not None:
            entry[name] = getattr(operand, name)
    return entry


def _spot_patterns(
    ops: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Give each spot row without a ray pattern an even one over the pupil.

    Every ray of ``rms_spot_size`` counts the same. A ray on the outer ring of
    ``"hexapolar"`` stands for about half the area of the others, so that this
    pattern needs more rings (8) than ``"uniform"`` rays across the pupil (6);
    below that an optimizer can lower the merit and enlarge the spot. An
    ``rms_spot_size`` row that names no ``distribution`` and has a whole
    ``num_rays`` above 0 gets ``"uniform"`` and at least 12 of them.

    Args:
        ops: The operands, as ``_opt_operands`` returned them; not changed.

    Returns:
        The rows to build, and the ``spot_pattern`` warnings: one for the rows
        filled, one for the rows that name a pattern with too few rays.
    """
    rows: list[dict[str, Any]] = []
    filled: list[int] = []
    counts: list[int] = []
    few: list[int] = []
    for i, op in enumerate(ops):
        inputs = op["inputs"]
        count = inputs.get("num_rays")
        if op["name"] == "rms_spot_size" and type(count) is int and count >= 1:
            if "distribution" not in inputs:
                count = max(count, _SPOT_RAYS)
                inputs = {**inputs, "distribution": "uniform", "num_rays": count}
                op = {**op, "inputs": inputs}
                filled.append(i)
                counts.append(count)
            elif (inputs["distribution"] == "hexapolar" and count < 8) or (
                inputs["distribution"] == "uniform" and count < 6
            ):
                few.append(i)
        rows.append(op)
    warns: list[str] = []
    if filled:
        low, high = min(counts), max(counts)
        number = f"{low}" if low == high else f"{low} to {high}"
        warns.append(
            f'spot_pattern: operands {filled} name no ray pattern: "uniform" with '
            f"num_rays {number} is used, an even pattern over the pupil. To keep a "
            "num_rays under 12, name the distribution."
        )
    if few:
        warns.append(
            f"spot_pattern: operands {few}: so few rays can lower the merit and "
            'enlarge the spot. Use "uniform" with num_rays 12, and compare '
            "rms_spot_um before and after."
        )
    return rows, warns


def _refuse_own_operands(operands: Any) -> None:
    """Refuse an operand the window does not know, before its inputs are read.

    Args:
        operands: What the caller gave. A list too long for ``_opt_operands``,
            or no list at all, is left to it.

    Raises:
        ValueError: ``[bad_input]`` for a registered operand that is not one of
            Optiland's own.
    """
    if not isinstance(operands, list | tuple) or len(operands) > _MAX_OPT_OPERANDS:
        return
    for i, row in enumerate(operands):
        name = row.get("name") if isinstance(row, dict) else None
        if (
            isinstance(name, str)
            and name in operand_registry
            and name not in METRIC_DICT
        ):
            raise refuse(
                Refusal.BAD_INPUT,
                f"operands[{i}]: the window does not know the operand {name!r}; it "
                "takes Optiland's own operands only.",
                fix="use rms_spot_size rows at the fields, f2 and other Optiland "
                "operands",
            )


def _setup_operands(
    lens: Optic, ops: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[int], int]:
    """Make the operands fit the window, which takes one wavelength per row.

    An ``rms_spot_size`` row for ``"all"`` wavelengths becomes one row per
    wavelength of the lens. With target 0 each gets the row's weight divided by
    the square root of their number, so that together they count as the one row
    did, but for the distance between the colors. ``"primary"`` becomes the
    primary wavelength's number, which batched rows take.

    Args:
        lens: The session's lens.
        ops: The operands, as ``_spot_patterns`` returned them.

    Returns:
        The rows to build, the number of the caller's row each comes from, and
        how many of the caller's rows became more than one.

    Raises:
        ValueError: ``[bad_input]`` for a wavelength the window cannot hold;
            ``[out_of_range]`` for more than 200 rows after splitting.
    """
    colors = [float(wave.value) for wave in lens.wavelengths.wavelengths]
    rows: list[dict[str, Any]] = []
    origins: list[int] = []
    split = 0
    for i, op in enumerate(ops):
        where = f"operands[{i}]"
        parts = [op]
        if op["name"] == "rms_spot_size" and op["inputs"].get("wavelength") == "all":
            weight = op["weight"]
            if op["target"] == 0:
                weight /= math.sqrt(len(colors))
            parts = [
                {**op, "weight": weight, "inputs": {**op["inputs"], "wavelength": c}}
                for c in colors
            ]
            split += len(colors) > 1
        for part in parts:
            if "wavelength" in part["inputs"]:
                color = part["inputs"]["wavelength"]
                if color == "primary":
                    color = float(lens.wavelengths.primary_wavelength.value)
                    part = {**part, "inputs": {**part["inputs"], "wavelength": color}}
                if not (
                    isinstance(color, numbers.Real)
                    and not isinstance(color, bool)
                    and 0 < color < math.inf
                ):
                    raise refuse(
                        Refusal.BAD_INPUT,
                        f"{where}.wavelength must be a number above 0 in um or "
                        f"'primary' for the window, got {color!r}.",
                        fix="give one wavelength of the lens per row; only an "
                        "rms_spot_size row takes 'all'",
                    )
            rows.append(part)
            origins.append(i)
    if len(rows) > _MAX_OPT_OPERANDS:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"the operands are {len(rows)} rows once each wavelength has its own; "
            f"at most {_MAX_OPT_OPERANDS} are taken.",
            fix="give fewer rows, or name one wavelength per row",
        )
    return rows, origins, split


def _python_numbers(value: Any) -> Any:
    """Return ``value`` with its NumPy numbers and arrays made Python's.

    Unlike :func:`json_safe` it leaves infinity and NaN as numbers, which the
    writer of a run's file then refuses.
    """
    if isinstance(value, dict):
        return {key: _python_numbers(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_python_numbers(item) for item in value]
    if isinstance(value, np.generic | np.ndarray):
        return value.tolist()
    return value


def _run_operands(
    lens: Optic, ops: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Make the operand rows of a run into those the window's panel shows.

    Each row goes alone through :func:`_setup_operands`, so that one the window
    cannot hold leaves the others in.

    Args:
        lens: The lens the rows are for.
        ops: The rows that ran, as ``_spot_patterns`` returned them.

    Returns:
        The rows in the window's form, none when there are more than it takes,
        and one text per thing the panel does not show of them.
    """
    shown: list[dict[str, Any]] = []
    texts: list[str] = []
    too_many = False
    for i, op in enumerate(ops):
        where = f"operands[{i}] {op['name']}"
        # asked here: _setup_operands need not refuse such a name
        if op["name"] not in METRIC_DICT:
            texts.append(f"{where}: not known to the window")
            continue
        try:
            parts, _, _ = _setup_operands(lens, [op])
        except ValueError as exc:
            code = _refusal_code(exc)
            if code == Refusal.OUT_OF_RANGE.value:
                too_many = True
            elif code == Refusal.BAD_INPUT.value:
                texts.append(f"{where}: its wavelength is not known to the window")
            else:
                raise
            continue
        if len(parts) > 1:
            texts.append(f"{where}: one row per wavelength")
        if op["name"] == "edge_thickness":
            texts.append(f"{where}: the window may read it at other beam heights")
        for part in parts:
            entry = {"type": part["name"], "weight": part["weight"]}
            for key, name in (
                ("target", "target"),
                ("min", "min_val"),
                ("max", "max_val"),
            ):
                if part[key] is not None:
                    entry[name] = part[key]
            entry["input_data"] = part["inputs"]
            shown.append(entry)
    if too_many or len(shown) > _MAX_SETUP_ROWS:
        return [], ["operands: too many rows"]
    return shown, texts


def _run_file(
    lens: Optic,
    record: dict[str, Any],
    *,
    rows: list[dict[str, Any]],
    ops: list[dict[str, Any]],
    maxiter: int,
    notes: list[str],
    zoom: Zoom | None = None,
    rim: design_verify.Rim | None = None,
) -> bytes:
    """Return the file of a kept run: the lens, the window's setup and the record.

    Args:
        lens: The lens after the run, on a zoom that of position 0.
        record: ``tool``, ``arguments``, ``stop_reason``, ``run_time_s``,
            ``warnings`` and the tool's own keys.
        rows: The variables, as ``_opt_variables`` returned them.
        ops: The operands, as ``_spot_patterns`` returned them.
        maxiter: The budget of residual evaluations of the call.
        notes: What of the call the panel does not show, the operands aside.
        zoom: The table of a zoom, or None for a plain lens. A zoom gets the
            window's table of positions and no optimizer setup.
        rim: The lens's mounting rim, written as ``optivibe_rim``, else None.

    Returns:
        The file as UTF-8 bytes: the lens as Optiland's writer puts it, with
        JSON's Infinity, the setup and the record as strict JSON.

    Raises:
        ValueError: For a number of the setup or the record that is not finite.
    """
    record = dict(record)
    if zoom is None:
        operands, texts = _run_operands(lens, ops)
        notes = [*notes, *texts]
        name, section = (
            "optimization",
            {
                "schema": 1,
                "variables": [_variable_entry(row) for row in rows],
                "operands": operands,
                "optimizer": "DampedLeastSquares",
                "settings": {"maxiter": maxiter},
            },
        )
    else:
        table = zoom_table(lens, zoom)
        record["positions"] = [
            {"name": row["name"], "gaps": row["gaps"]} for row in table
        ]
        name, section = (
            "multi_configuration",
            {
                "schema": 1,
                "names": list(zoom.names),
                "surfaces": list(zoom.surfaces),
                "gaps": [[row["gaps"][str(s)] for s in zoom.surfaces] for row in table],
                "active": 0,
                "fits": True,
            },
        )
    run = {
        "schema": 1,
        "tool": record.pop("tool"),
        "time": datetime.now(UTC).isoformat(),
        **record,
        "not_in_setup": notes,
    }
    added = {
        "gui": _python_numbers({"schema": 1, name: section}),
        "optivibe_run": _python_numbers(run),
    }
    json.dumps(added, allow_nan=False)  # ours are strict JSON
    # Optiland's writer for the lens: its infinities are JSON's Infinity (written
    # as texts, its loader keeps them texts), and a text such as "NaN" stays one.
    document = _with_rim({**lens.to_dict(), **added}, rim)
    return json.dumps(document, cls=OptilandEncoder).encode("utf-8")


def _window_edges(
    lens: Optic,
    wire: dict[str, Any],
    problem: OptimizationProblem,
    added: list[Any],
    origins: list[int],
) -> str | None:
    """Judge the edge rows as the window will read them, and drop what it cannot.

    A lens that travels to the window carries no beam heights, so the window
    measures every edge at the paraxial ones, and this tool at the traced beam.
    An edge floor that has no value at the paraxial heights, or that is broken
    at them and not at the traced beam, is taken out of the problem.

    Args:
        lens: The copy the problem was built on, at the traced beam sizes.
        wire: The lens as it is sent to the window.
        problem: The built problem; left-out floor rows are removed from it.
        added: The operands ``add_physical_constraints`` returned.
        origins: The number of the caller's row behind each of the first rows of
            the problem.

    Returns:
        The ``window_edges`` warning naming the floors left out in row order, or
        None when none was.

    Raises:
        ValueError: ``[optic_refused]`` when the lens cannot be rebuilt;
            ``[bad_input]`` for an edge row of the caller's without a value in
            the window or whose ``surface_number`` starts no gap; ``[out_of_range]``
            for more than 500 rows.
    """
    with _fail_as("the lens to send could not be rebuilt"):
        # as the window reads it: the wire has infinity and NaN as texts
        rebuilt = links.lens_from_data(json_restore(wire))
    floors = {id(operand) for operand in added}
    total = len(lens.surfaces)
    dropped = set()
    edges: list[str] = []
    for number, operand in enumerate(problem.operands.operands):
        if operand.operand_type != "edge_thickness":
            continue
        start = operand.input_data["surface_number"]
        # a floor's number is the builder's own; a caller's can be anything
        if id(operand) not in floors and not (
            type(start) is int and (0 <= start <= total - 2 or -total <= start <= -2)
        ):
            raise refuse(
                Refusal.BAD_INPUT,
                f"operands[{origins[number]}] (edge_thickness): surface_number "
                f"{repr(start)[:40]} starts no gap of the lens.",
                fix=f"give the first surface of the gap, 0 to {total - 2}",
            )
        gap = int(start) % total
        metric = operand_registry.get(operand.operand_type)
        try:
            value = _scalar(metric(**{**operand.input_data, "optic": rebuilt}))
        except Exception:  # noqa: BLE001 - the window has no value here
            value = math.nan
        if id(operand) not in floors:
            if not math.isfinite(value):
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"operands[{origins[number]}] (edge_thickness after surface "
                    f"{gap}): the window cannot read this edge at its paraxial "
                    "beam heights.",
                    fix="leave the row out and check the edge with verify_lens "
                    "after the run",
                )
            continue
        # a floor as depth and floor, behind a mirror with both signs turned
        sign, floor = 1.0, operand.min_val
        if floor is None:
            sign, floor = -1.0, -operand.max_val
        if math.isfinite(value):
            if sign * value >= floor - _FLOOR_SLACK_MM:
                continue
            # without beam heights it is not read, so that reading changes nothing
            if all(lens.surfaces[i].semi_aperture is not None for i in (gap, gap + 1)):
                try:
                    there = sign * _scalar(operand.value)
                except Exception:  # noqa: BLE001 - broken in the window: left out
                    there = math.nan
                if math.isfinite(there) and there < floor - _FLOOR_SLACK_MM:
                    continue  # broken at the beam too: it is there to mend it
        dropped.add(id(operand))
        edges.append(f"after surface {gap} (floor {floor:.4g} mm)")
    problem.operands.operands = [
        operand for operand in problem.operands.operands if id(operand) not in dropped
    ]
    count = len(problem.operands.operands)
    if count > _MAX_SETUP_ROWS:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"the setup holds {count} rows, floor rows counted; the window takes "
            f"{_MAX_SETUP_ROWS}.",
            fix="give fewer rows, or floors null",
        )
    if not edges:
        return None
    return (
        "window_edges: Run in the window does not watch these edges, because the "
        "window measures an edge at the paraxial beam heights and this tool at the "
        f"traced beam: {', '.join(edges)}. Tell the user before they press Run. After "
        "it call get_viewer_lens and verify_lens, which finds an edge that is gone, "
        "not one that is only thinner than the floor."
    )


def _setup_refusal(reply: dict[str, Any]) -> ValueError:
    """The refusal for a window's answer that did not take a setup."""
    why = reply.get("why")
    if reply.get("ok") is False:
        if why == "busy":
            return refuse(Refusal.VIEWER_BUSY, "the viewer window is busy.")
        if why == "pending":
            return refuse(
                Refusal.VIEWER_BUSY,
                "the window holds a result of the person's own run.",
                fix="ask them to press Apply or Discard",
            )
        if why == "edited":
            return refuse(
                Refusal.VIEWER_EDITED, "the person has edited the lens in the window."
            )
    fix = (
        "tell the person that the optimizer could not be set up in the window, and why"
    )
    if reply.get("ok") is False and why == "refused":
        reason = reply.get("reason")
        kept = ""
        if isinstance(reason, str):
            kept = "".join(c for c in reason if c.isprintable())[:200].strip()
        return refuse(
            Refusal.VIEWER_FAILED,
            f"the window refused the setup: {kept or 'the window gave no reason'}.",
            fix=fix,
        )
    return refuse(
        Refusal.VIEWER_FAILED, "the viewer could not take the setup.", fix=fix
    )


def _opt_floors_arg(floors: Any) -> Any:
    """Check the ``floors`` argument and say which floors ``optimize`` applies.

    Args:
        floors: ``"default"``, None (no floors), or a dict that REPLACES the
            defaults, whose keys are a subset of ``_FLOOR_KEYS`` and whose
            values are numbers greater than 0. A key given as null is omitted.
            A key may also have the name ``evaluate`` has for it, with ``_mm``.

    Returns:
        The string ``"default"``, None, or the dict of active floors.

    Raises:
        ValueError: ``[bad_input]`` for any other value, an unknown key, a value
            that is not a number or not greater than 0, an empty dict and a
            dict whose values are all null.
    """
    if floors is None or isinstance(floors, str):
        if floors is None or floors == "default":
            return floors
        raise refuse(
            Refusal.BAD_INPUT,
            f"floors must be 'default', null, or a dict of {', '.join(_FLOOR_KEYS)}, "
            f"got {floors!r}.",
            fix="use 'default', pass null to run without floors, or give a dict of "
            "the floor names",
        )
    if not isinstance(floors, dict):
        raise refuse(
            Refusal.BAD_INPUT,
            f"floors must be 'default', null, or a dict of {', '.join(_FLOOR_KEYS)}, "
            f"got {floors!r}.",
        )
    for key, other in _FLOOR_OTHER_NAMES.items():
        floors = _one_name("floors", floors, key, other)
    unknown = sorted(set(floors) - set(_FLOOR_KEYS), key=str)
    if unknown:
        raise refuse(
            Refusal.BAD_INPUT,
            f"floors has unknown keys {unknown}; the keys are "
            f"{', '.join(_FLOOR_KEYS)}.",
        )
    active = {
        key: _number(f"floors.{key}", value, positive=True)
        for key, value in floors.items()
        if value is not None
    }
    if not active:
        raise refuse(
            Refusal.BAD_INPUT,
            f"floors must give at least one of {', '.join(_FLOOR_KEYS)} as a number "
            "greater than 0; pass null to run without floors.",
        )
    return active


def _default_floors(efl: float) -> dict[str, float]:
    """Return the ``"default"`` floors for a lens of this effective focal length.

    Args:
        efl: The lens's paraxial focal length in mm; only its magnitude matters.

    Returns:
        ``min_center_air``, ``min_center_glass`` and ``min_edge_glass``: each
        center floor the larger of its own minimum and its share of |EFL|, and
        the edge floor that share of the glass centre floor. ``min_edge_air`` is
        not applied.
    """
    magnitude = abs(efl)
    glass = max(_MIN_CENTER_GLASS_FLOOR, _CENTER_GLASS_SHARE * magnitude)
    return {
        "min_center_air": max(_MIN_CENTER_AIR_FLOOR, _CENTER_AIR_SHARE * magnitude),
        "min_center_glass": glass,
        "min_edge_glass": _DEFAULT_EDGE_RATIO * glass,
    }


#: The floor rows ``add_physical_constraints`` can return, by warning kind.
_FLOOR_ROW_KINDS = {"center_thickness": "centre", "edge_thickness": "edge"}

#: The floor key of a row, by its operand type and whether its gap is air.
_FLOOR_ROW_KEYS = {
    ("center_thickness", False): "min_center_glass",
    ("center_thickness", True): "min_center_air",
    ("edge_thickness", False): "min_edge_glass",
    ("edge_thickness", True): "min_edge_air",
}

#: The share of its floor a row some variable can move may stop short of it.
_FREE_FLOOR_REL_TOL = 0.01

#: ``quality_worse``: the growth of the merit without the floor rows that is
#: reported, and the size under which that merit is noise.
_QUALITY_WORSE_FACTOR = 1.5
_QUALITY_WORSE_MIN = 1e-12


def _set_edge_heights(lens: Optic) -> str | None:
    """Give the lens the beam heights the edge floors of a plain lens are read at.

    These are the semi-diameters of the traced beam, as the check of a lens takes
    them; when a surface has none, the paraxial beam heights. They are set as
    explicit heights, so that Optiland's floors replace neither them nor the
    normalization of a surface; once the floor rows are made, see
    ``_release_heights``. A lens that is kept gets derived heights again
    (``_store_heights``).

    Args:
        lens: The lens; the semi-apertures of surfaces 1 to N-2 are written, in
            the paraxial fallback those of every surface.

    Returns:
        None, or the ``floor_heights_stale`` warning when the heights are not
        those of the beam that fills the stop.
    """
    try:
        beams = design_verify.trace_beams(lens)
    except Exception:  # noqa: BLE001 - the paraxial heights, and said
        beams = None
    if beams is not None and beams.radii is not None:
        sizes = {k: beams.radii.get(k) for k in range(1, len(lens.surfaces) - 1)}
        if all(
            size is not None and math.isfinite(size) and size > 0
            for size in sizes.values()
        ):
            for k, size in sizes.items():
                lens.surfaces[k].set_semi_aperture(size)
            if beams.aiming_note is None:
                return None
            return (
                "floor_heights_stale: the beam that fills the stop was not traced; "
                "edge floors use the sizes of the paraxial aiming, whose beam can be "
                "narrower. Tell the user."
            )
    why = _refresh_semi_diameters(lens)
    _hold_heights(lens)
    if why is not None:
        return f"floor_heights_stale: {why}; edge floors may use old beam heights"
    return (
        "floor_heights_stale: the beam was not traced on every surface; edge floors "
        "use the paraxial beam heights. Tell the user."
    )


def _refresh_semi_diameters(lens: Optic) -> str | None:
    """Give the lens derived semi-apertures at the paraxial beam heights it has now.

    ``update_paraxial`` leaves an explicit semi-aperture alone and also sets
    other values of some surfaces, such as the normalization radius. So it runs
    on a copy without any height, and only the heights are carried over.

    Args:
        lens: The lens to refresh; every surface's height is written, and is
            derived, so that later edits of the lens replace it.

    Returns:
        None, or why the lens was left as it was.
    """
    try:
        trial = copy.deepcopy(lens)
        for surface in trial.surfaces:
            surface.semi_aperture = None
        trial.updater.update_paraxial()
        heights = [surface.semi_aperture for surface in trial.surfaces]
        if not all(math.isfinite(_scalar(height)) for height in heights[1:-1]):
            return "a paraxial beam height is not finite"
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    for surface, height in zip(lens.surfaces, heights, strict=True):
        surface.set_derived_semi_aperture(height)
    return None


def _hold_heights(lens: Optic) -> None:
    """Make the heights of surfaces 1 to N-2 explicit for as long as a run lasts.

    Args:
        lens: The copy a run is made on; a missing height is left missing.
    """
    for surface in list(lens.surfaces)[1:-1]:
        if surface.semi_aperture is not None:
            surface.set_semi_aperture(surface.semi_aperture)


def _release_heights(lens: Optic) -> None:
    """Give a lens normalized by its heights the paraxial ones for its run.

    Optiland takes the normalization of a chebyshev, zernike, forbes or nurbs
    surface from the height at every update of a run, and again at every later
    edit. Held traced heights would leave a kept lens with a normalization that
    the next edit changes, and with it the shape. This is done as soon as the
    floor rows are made, so that everything said about the start is read at the
    heights of the run. The normalization itself is left to the run.

    Args:
        lens: The copy the run is made on. Without such a surface, or when the
            refresh fails, its heights stay as they are.
    """
    # asked as Optiland's own updater asks it
    if any(
        surface.surface_type and descriptor_for_type(surface.surface_type).normalized
        for surface in lens.surfaces
    ):
        _refresh_semi_diameters(lens)


def _store_heights(lens: Optic) -> None:
    """Replace the heights of a run on a lens that is kept.

    Args:
        lens: The lens about to be stored. It gets derived paraxial heights, or
            none when they cannot be computed, never the heights of the run.
    """
    if _refresh_semi_diameters(lens) is not None:
        for surface in lens.surfaces:
            surface.semi_aperture = None


@dataclass(frozen=True)
class _FloorRows:
    """The floor rows that stand on one lens of a run.

    Attributes:
        lens: The lens the rows are on.
        added: The operands ``add_physical_constraints`` returned, of these rows.
        free_gaps: The surface numbers of the thickness variables that move a
            gap of this lens, normalized; they can move both kinds of row.
        curved_gaps: The surface numbers of the radius, reciprocal_radius,
            conic and asphere_coeff variables, normalized; they can move an
            edge, never a centre.
        at: The text after a surface number in a warning: empty, or `` at `` and
            the name of a zoom's position. With a name no row is a dummy: a
            moving gap of 0 mm is a real gap.
    """

    lens: Optic
    added: list[Any]
    free_gaps: set[int]
    curved_gaps: set[int]
    at: str = ""


def _gap_name(gap: int, at: str = "") -> str:
    """A gap as the floor warnings and ``why`` name it."""
    return f"gap after surface {gap}{at}"


class _Short(NamedTuple):
    """A floor row, some variable can move, that is under its floor.

    Attributes:
        share: The share of the floor by which the value is under it, or
            infinity when the row cannot be judged.
        surface: The surface number of the gap, or None when no row was judged.
        gap: The value in mm, signed: positive on the side the floor asks for,
            also of a mirrored gap; None when it cannot be judged.
        floor: The floor in mm, a magnitude, or None likewise.
    """

    share: float
    surface: int | None
    gap: float | None
    floor: float | None


def _worst(shorts: list[_Short]) -> _Short | None:
    """The row with the largest shortfall, or None when none is short."""
    return max(shorts, key=lambda short: short.share, default=None)


def _floor_violation_note(
    operand: Any,
    gap: int,
    kind: str,
    *,
    rel_tol: float = 0.0,
    ending: str = ", and no variable can change it",
    at: str = "",
    judged: tuple[float, str] | None = None,
) -> str | None:
    """The warning for a floor row that is under its floor.

    A floor row no variable can reach only distorts the merit,
    so it is dropped; when it is already broken the loss is reported instead.

    Args:
        operand: The floor row, still carrying its ``input_data``.
        gap: The normalized surface number whose gap the row bounds.
        kind: ``"centre"`` or ``"edge"``, per :data:`_FLOOR_ROW_KINDS`.
        rel_tol: The share of the floor's magnitude the value may be under it.
        ending: The text that closes the warning, separator included.
        at: The text after the surface number, as ``_FloorRows.at``.
        judged: The value to judge in place of the row's own, and the text after
            it, as ``_edge_at_traced_size`` returns them.

    Returns:
        The ``floor_violation`` warning naming the row's current value and its
        floor as given, or None when the row is satisfied or its value is not
        finite. A mirrored row (a gap behind a mirror) holds its floor in
        ``max_val`` against a negative value; it is judged by magnitude and its
        floor named as a magnitude.
    """
    value, where = (_scalar(operand.value), "") if judged is None else judged
    if operand.min_val is not None:
        floor = float(operand.min_val)
        below = value < floor - rel_tol * abs(floor)
    elif operand.max_val is not None:
        floor = -float(operand.max_val)
        below = value > -floor + rel_tol * abs(floor)
    else:
        return None
    if not below or not math.isfinite(value):
        return None
    return (
        f"floor_violation: the {_gap_name(gap, at)} is {value:.4g} mm{where}, "
        f"under its {kind} floor {floor:.4g} mm{ending}"
    )


def _floor_row_is_free(
    kind: str,
    gap: int,
    total: int,
    free_gaps: set[int],
    curved_gaps: set[int],
) -> bool:
    """Whether some variable can still move this floor row.

    Read per row type: a centre row answers to a thickness variable on its
    gap alone, while an edge row also answers to a radius, reciprocal_radius,
    conic or asphere_coeff variable on either surface bounding the gap — a curvature
    can never change a centre thickness.

    Args:
        kind: ``"centre"`` or ``"edge"``, per :data:`_FLOOR_ROW_KINDS`.
        gap: The normalized surface number of the gap the row bounds.
        total: The number of surfaces in the lens.
        free_gaps: The normalized surfaces carrying thickness variables.
        curved_gaps: The normalized surfaces carrying radius,
            reciprocal_radius, conic or asphere_coeff variables.
    """
    if gap in free_gaps:
        return True
    if kind != "edge":
        return False
    return gap in curved_gaps or (gap + 1) % total in curved_gaps


def _floor_row_is_dropped(group: _FloorRows, kind: str, gap: int) -> bool:
    """Whether :func:`_drop_dummy_floor_rows` takes this floor row off the merit.

    Args:
        group: The rows the row belongs to.
        kind: ``"centre"`` or ``"edge"``, per :data:`_FLOOR_ROW_KINDS`.
        gap: The normalized surface number of the gap the row bounds.
    """
    lens = group.lens
    # Zero-thickness gaps belong to the dummy rule alone.
    if not group.at and _scalar(lens.surfaces[gap].thickness) == 0.0:
        return gap not in group.free_gaps and _is_air_gap(lens, gap)
    return not _floor_row_is_free(
        kind, gap, len(lens.surfaces), group.free_gaps, group.curved_gaps
    )


def _capped_floors(
    groups: list[_FloorRows], floors: dict[str, float]
) -> dict[str, float]:
    """Lower the default floors to fit the lens, and write them on its rows.

    The smallest value of a kind of floor is taken over the rows of all groups
    that stay in the merit, that some variable can move and that can be read.
    With ``m`` that value and ``D`` the full floor, the floor is ``min(D, m,
    max(0.8 m, D / 3))``; it is ``D`` when there is no such row or ``m`` is 0 or
    less. An edge without beam heights is not read, so that reading changes
    nothing on the lens.

    Args:
        groups: The floor rows, on lenses before any run. Every row of a kind,
            the ones to be dropped too, is given that kind's floor with the
            row's sign.
        floors: The full floors, by their ``_FLOOR_KEYS`` name.

    Returns:
        The floors written, with the keys of ``floors``.
    """
    rows: list[tuple[str, Any]] = []
    depths: dict[str, list[float]] = {}
    for group in groups:
        lens = group.lens
        total = len(lens.surfaces)
        for operand in group.added:
            number = operand.input_data.get("surface_number")
            kind = _FLOOR_ROW_KINDS.get(operand.operand_type)
            if number is None or kind is None:
                continue
            gap = int(number) % total
            key = _FLOOR_ROW_KEYS[operand.operand_type, _is_air_gap(lens, gap)]
            rows.append((key, operand))
            if _floor_row_is_dropped(group, kind, gap) or not _floor_row_is_free(
                kind, gap, total, group.free_gaps, group.curved_gaps
            ):
                continue
            if kind == "edge" and any(
                lens.surfaces[i].semi_aperture is None for i in (gap, gap + 1)
            ):
                continue
            try:
                value = _scalar(operand.value)
            except Exception:  # a row that cannot be read is passed over
                continue
            # A mirrored row holds its floor in max_val, against a negative value.
            depth = value if operand.min_val is not None else -value
            if math.isfinite(depth):
                depths.setdefault(key, []).append(depth)
    capped = dict(floors)
    for key, full in floors.items():
        smallest = min(depths.get(key, ()), default=0.0)
        if smallest > 0:
            least = max(_CAP_SHARE * smallest, _CAP_LEAST * full)
            capped[key] = min(full, smallest, least)
    for key, operand in rows:
        if operand.min_val is not None:
            operand.min_val = capped[key]
        else:
            operand.max_val = -capped[key]
    return capped


def _drop_dummy_floor_rows(
    problem: OptimizationProblem, group: _FloorRows
) -> list[str]:
    """Remove the floor rows no variable can move, and warn when they are broken.

    Two kinds of row can cost the merit nothing but a constant. A dummy: a gap
    whose thickness is exactly 0, that is air, and that carries no thickness
    variable — it holds nothing and cannot move. An untouched row: a row of a
    real gap that no variable can change — read per row type,
    because a centre row answers only to a thickness variable on its gap and
    an edge row also to a radius, reciprocal_radius, conic or asphere term on
    either bounding surface. Both are dropped before ``enable_batching``; a
    dropped row already under its floor is reported by a ``floor_violation``
    warning instead of silently vanishing. A glass gap of 0 thickness keeps its
    row, because glass of no thickness is a real fault worth penalizing even
    when nothing can fix it, and so does any row of a gap the optimizer may
    still move.

    Args:
        problem: The problem being built, still unbuilt by the batch evaluator.
        group: The floor rows of one lens of the problem.

    Returns:
        The ``floor_violation`` warnings of the dropped rows, in row order.
    """
    total = len(group.lens.surfaces)
    dropped = set()
    notes: list[str] = []
    for operand in group.added:
        number = operand.input_data.get("surface_number")
        if number is None:
            continue
        kind = _FLOOR_ROW_KINDS.get(operand.operand_type)
        if kind is None:
            continue
        gap = int(number) % total
        if not _floor_row_is_dropped(group, kind, gap):
            continue
        dropped.add(id(operand))
        note = _floor_violation_note(operand, gap, kind, at=group.at)
        if note is not None:
            notes.append(note)
    if dropped:
        remaining = []
        for operand in problem.operands.operands:
            if id(operand) not in dropped:
                remaining.append(operand)
        problem.operands.operands = remaining
    return notes


def _drop_unread_floor_rows(
    problem: OptimizationProblem, lens: Optic, added: list[Any]
) -> str | None:
    """Take the edge floor rows with no value off the merit, and name them.

    ``edge_thickness`` reads an edge at the larger of the beam heights of its
    two surfaces. A surface without a sag there gives the row no finite value,
    and the start of a run with such a row is refused. An edge without beam
    heights is not read, so that reading changes nothing on the lens. A row
    whose reading raises stays in the merit.

    Args:
        problem: The problem being built, without its dropped rows; call this
            before ``enable_batching``.
        lens: The copy the problem was built on, before any run.
        added: The operands ``add_physical_constraints`` returned; the list is
            not changed, so these rows are still judged after a run.

    Returns:
        The ``floor_left_out`` warning naming the edges in row order, or None
        when no row was taken off.
    """
    total = len(lens.surfaces)
    kept = {id(operand) for operand in problem.operands.operands}
    unread = set()
    edges: list[str] = []
    for operand in added:
        if id(operand) not in kept or operand.operand_type != "edge_thickness":
            continue
        gap = int(operand.input_data["surface_number"]) % total
        heights = [lens.surfaces[i].semi_aperture for i in (gap, gap + 1)]
        if any(height is None for height in heights):
            continue
        try:
            value = _scalar(operand.value)
        except Exception:  # it stays: the start check says what raised
            continue
        if math.isfinite(value):
            continue
        unread.add(id(operand))
        height = max(_scalar(height) for height in heights)
        edges.append(f"after surface {gap} ({height:.4g} mm)")
    if not unread:
        return None
    problem.operands.operands = [
        operand for operand in problem.operands.operands if id(operand) not in unread
    ]
    return (
        "floor_left_out: no floor holds these edges in this run, because they have "
        f"no value at the beam height used: {', '.join(edges)}. verify_lens judges "
        "glass edges and the air between elements at the traced beam size."
    )


def _traced_floor_sizes(groups: list[_FloorRows]) -> tuple[dict[int, float], bool]:
    """Trace the sizes the elements of the lenses of the floor rows have.

    Args:
        groups: The floor rows; a lens in two groups is traced once.

    Returns:
        The largest traced semi-diameter in mm per surface over the lenses, and
        whether every field and wavelength of each could be traced.
    """
    lenses = {id(group.lens): group.lens for group in groups}.values()
    parts = [design_verify.traced_semi_diameters(lens) for lens in lenses]
    sizes = design_verify.largest_semi_diameters(part[0] for part in parts)
    return sizes, all(part[1] for part in parts)


def _edge_at_traced_size(
    lens: Optic,
    operand: Any,
    gap: int,
    traced: Callable[[], tuple[dict[int, float], bool]],
) -> tuple[float, str] | None:
    """Measure the edge of a glass gap whose floor row has no finite value.

    The row reads both faces at its stored beam heights; ``verify_lens`` judges
    the edge at the traced sizes, with a flat rim on a face that ends early.

    Args:
        lens: The lens the row is on.
        operand: The edge floor row.
        gap: The normalized surface number whose gap the row bounds.
        traced: Returns what ``_traced_floor_sizes`` does; it is called only for
            a row that can be judged so.

    Returns:
        The edge thickness in mm and the text that says how it was read, or None
        when the row is not of a glass gap of some thickness or the edge has no
        value this way either.
    """
    if (
        _is_air_gap(lens, gap)
        or operand.min_val is None
        or not _scalar(lens.surfaces[gap].thickness) > 0
    ):
        return None
    sizes, whole = traced()
    if not (whole and gap in sizes and gap + 1 in sizes):
        return None
    edge, short = design_verify.element_edge(lens, gap, sizes)
    if edge is None or not math.isfinite(edge):
        return None
    if short is None:
        return edge, " (at the traced beam size)"
    return edge, f" (flat rim on surface {short})"


def _floor_result_warnings(
    groups: list[_FloorRows],
    shortfalls: list[_Short] | None = None,
    restored: bool = False,
) -> list[str]:
    """Judge every floor row, kept or dropped, on the lens a run left.

    A row some variable can move is a penalty the run may stop a little short
    of, so it is reported only more than 1 % under its floor; any other row is
    judged strictly. A dummy air gap has no centre to hold, and its edge is
    judged only when a curvature could have moved it. An edge row without a
    finite value is judged as ``_edge_at_traced_size`` reads it.

    Args:
        groups: The floor rows, on the lenses of the kept result or of the
            restored copy, their semi-apertures set for the judgement when edge
            floors apply.
        shortfalls: When given, gets a ``_Short`` for every warning of a row
            some variable can move.
        restored: Whether the lens judged is the one from before the call; a
            row some variable can move then ends with "this is the lens from
            before the call".

    Returns:
        The ``floor_violation`` and ``floor_check_failed`` warnings, in row
        order. A row that cannot be judged is a warning, never a refusal.
    """
    notes: list[str] = []
    traced = functools.cache(lambda: _traced_floor_sizes(groups))
    for group, operand in ((g, o) for g in groups for o in g.added):
        lens, total = group.lens, len(group.lens.surfaces)
        number = operand.input_data.get("surface_number")
        kind = _FLOOR_ROW_KINDS.get(operand.operand_type)
        if number is None or kind is None:
            continue
        gap = int(number) % total
        free = True  # until the row says otherwise
        try:
            free = _floor_row_is_free(
                kind, gap, total, group.free_gaps, group.curved_gaps
            )
            dummy = (
                not group.at
                and gap not in group.free_gaps
                and _scalar(lens.surfaces[gap].thickness) == 0.0
                and _is_air_gap(lens, gap)
            )
            if dummy and not (kind == "edge" and free):
                continue
            # An edge without beam heights is not read, so that reading changes
            # nothing on the lens.
            if kind == "edge" and any(
                lens.surfaces[i].semi_aperture is None for i in (gap, gap + 1)
            ):
                continue
            value = _scalar(operand.value)
            judged = None
            if not math.isfinite(value):
                if kind != "edge":
                    raise ValueError(f"the value is {value}")
                judged = _edge_at_traced_size(lens, operand, gap, traced)
                if judged is None:
                    notes.append(
                        f"floor_check_failed: the gap after surface {gap}{group.at}, "
                        "edge floor: it has no finite value, so it was not judged"
                    )
                    if free and shortfalls is not None:
                        shortfalls.append(_Short(math.inf, gap, None, None))
                    continue
            rel_tol = _FREE_FLOOR_REL_TOL if free else 0.0
            if dummy:
                ending = (
                    "; the gap has no thickness variable, so nothing held this floor"
                )
            elif free and restored:
                ending = "; this is the lens from before the call"
            elif free:
                ending = "; run optimize again from here, or change the floor"
            else:
                ending = ", and no variable can change it"
            note = _floor_violation_note(
                operand,
                gap,
                kind,
                rel_tol=rel_tol,
                ending=ending,
                at=group.at,
                judged=judged,
            )
            if note is not None and free and shortfalls is not None:
                # the share of its floor by which the row is under it
                read = value if judged is None else judged[0]
                if operand.min_val is not None:
                    floor, depth = float(operand.min_val), read
                else:  # a mirrored row, against a negative value
                    floor, depth = -float(operand.max_val), -read
                share = (floor - depth) / abs(floor)
                shortfalls.append(_Short(share, gap, depth + 0.0, floor))
        except Exception as exc:
            note = (
                f"floor_check_failed: the gap after surface {gap}{group.at}, "
                f"{kind} floor: {type(exc).__name__}: {exc}"
            )
            if free and shortfalls is not None:
                shortfalls.append(_Short(math.inf, gap, None, None))
        if note is not None:
            notes.append(note)
    return notes


def _merit_without(problem: OptimizationProblem, added: list[Any]) -> float:
    """The merit of a run's problem without the floor rows ``added``."""
    floor_rows = {id(operand) for operand in added}
    residuals = np.asarray(problem.residual_vector()).ravel()
    keep = np.ones(residuals.size, dtype=bool)
    # one residual per operand, in order; the rows of the blocks follow
    for i, operand in enumerate(problem.operands.operands):
        keep[i] = id(operand) not in floor_rows
    return float(np.sum(residuals[keep] ** 2))


def _zoom_floor_groups(
    problem: OptimizationProblem,
    views: list[Optic],
    zoom: Zoom,
    rows: list[dict[str, Any]],
    floors: dict[str, float],
    weight: float,
) -> list[_FloorRows]:
    """Put the floor rows of a zoom on its problem.

    What a gap that stays is, is the same at every position, so its rows stand
    once, on position 0; the centre of a gap that moves has a row on each
    position. ``add_physical_constraints`` is called on position 0's lens with
    every floor, and on the others with the centre floors alone, when there are
    any: an edge limit would make Optiland refresh that lens, for rows that are
    not used. The rows not kept are taken off the problem at once.

    Args:
        problem: The problem of the run.
        views: The position lenses, position 0 first.
        zoom: The table of the zoom.
        rows: The variables, as ``_opt_variables`` returned them.
        floors: The floors, by their ``_FLOOR_KEYS`` name.
        weight: The weight of every row.

    Returns:
        The group of the gaps that stay, then one group per position.
    """
    total = len(views[0].surfaces)
    centres = {k: v for k, v in floors.items() if k.startswith("min_center")}
    added = []
    for index, view in enumerate(views):
        wanted = centres if index else floors
        added.append(
            problem.add_physical_constraints(
                view, **wanted, mode="penalty", weight=weight
            )
            if wanted
            else []
        )

    def moves(operand: Any) -> bool:
        return int(operand.input_data["surface_number"]) % total in zoom.surfaces

    free: list[set[int]] = [set() for _ in views]
    shared: set[int] = set()
    curved: set[int] = set()
    for row in rows:
        surface = row["surface"] % total
        if row["type"] != "thickness":
            curved.add(surface)
        elif surface not in zoom.surfaces:
            shared.add(surface)
        else:
            for place in _variable_places(row["type"], surface, row["position"], zoom):
                free[place].add(surface)
    groups = [
        _FloorRows(views[0], [op for op in added[0] if not moves(op)], shared, curved)
    ]
    for i, (name, view) in enumerate(zip(zoom.names, views, strict=True)):
        own = [
            op for op in added[i] if op.operand_type == "center_thickness" and moves(op)
        ]
        groups.append(_FloorRows(view, own, free[i], curved, f" at {name}"))
    used = {id(op) for group in groups for op in group.added}
    unused = {id(op) for every in added for op in every} - used
    problem.operands.operands = [
        op for op in problem.operands.operands if id(op) not in unused
    ]
    return groups


def _spot_rows_warning(
    ops: list[dict[str, Any]], merit: dict[str, Any] | None, total: int
) -> str | None:
    """Recommend the default merit over ``rms_spot_size`` rows on the image.

    Args:
        ops: The operands, as ``_opt_operands`` returned them.
        merit: The default merit, as ``_opt_default_merit`` returned it.
        total: The number of surfaces.

    Returns:
        The ``spot_rows`` warning when there is no default merit and an
        ``rms_spot_size`` row has a target and stands on the image, else None. A
        row with only ``min`` or ``max`` is a limit.
    """
    if merit is not None:
        return None
    if not any(
        op["name"] == "rms_spot_size"
        and op["target"] is not None
        and op["inputs"].get("surface_number") in (-1, total - 1)
        for op in ops
    ):
        return None
    return (
        "spot_rows: each rms_spot_size row gives the optimizer a single number. For "
        'the image use default_merit {"kind": "spot"}: it gives every ray, and on '
        "four sample lenses it ended better than such rows for each color. Keep "
        "rms_spot_size with max as a limit. Tell the user."
    )


def _floor_start_warning(
    problem: OptimizationProblem, groups: list[_FloorRows], *, default: bool
) -> str | None:
    """Say which floors that stayed in the merit the starting lens breaks.

    Looked at are the floor rows still in the merit that some variable can move,
    with a positive floor and a finite value. A row that cannot be read is left
    out, and so is an edge without beam heights, so that reading changes nothing
    on the lens.

    Args:
        problem: The built problem, without its dropped rows.
        groups: The floor rows, on the copies the problem was built on, before
            any run.
        default: Whether the floors are the ``"default"`` ones.

    Returns:
        The ``floor_start`` warning with the number of broken floors and the one
        missed by the largest share, or None when no floor looked at is broken.
    """
    kept = {id(operand) for operand in problem.operands.operands}
    looked = broken = 0
    worst_share = -math.inf
    worst = ""
    for group, operand in ((g, o) for g in groups for o in g.added):
        lens, total = group.lens, len(group.lens.surfaces)
        try:
            if id(operand) not in kept:
                continue
            gap = int(operand.input_data["surface_number"]) % total
            kind = _FLOOR_ROW_KINDS.get(operand.operand_type)
            if kind is None or not _floor_row_is_free(
                kind, gap, total, group.free_gaps, group.curved_gaps
            ):
                continue
            if kind == "edge" and any(
                lens.surfaces[i].semi_aperture is None for i in (gap, gap + 1)
            ):
                continue
            value = _scalar(operand.value)
            # A mirrored row holds its floor in max_val, against a negative value.
            if operand.min_val is not None:
                depth, floor = value, float(operand.min_val)
            else:
                depth, floor = -value, -float(operand.max_val)
            if not (math.isfinite(value) and math.isfinite(floor) and floor > 0):
                continue
            looked += 1
            if not depth < (1 - _FREE_FLOOR_REL_TOL) * floor:
                continue
            broken += 1
            share = (floor - depth) / floor
            if share > worst_share:
                worst_share = share
                # + 0.0 turns -0.0 into 0.0
                worst = (
                    f"the gap after surface {gap}{group.at}: {value + 0.0:.4g} mm "
                    f"against its {kind} floor of {floor:.4g} mm"
                )
        except Exception:  # a report only: it never stops a run
            continue
    if not broken:
        return None
    hint = (
        "They come from the focal length, not from you: give your own floors, or null."
        if default
        else "They are the floors you gave."
    )
    return (
        f"floor_start: {broken} of {looked} floors were broken at the start, worst "
        f"{worst}. The optimizer may give up image quality for them. {hint}"
    )


def _quality_worse_warning(before: float | None, after: float | None) -> str | None:
    """Say that the merit without the floor rows got much worse over a run.

    Args:
        before: That merit before the run, finite, or None.
        after: That merit on the kept lens, finite, or None.

    Returns:
        The ``quality_worse`` warning when ``after`` is more than one and a half
        times ``before`` and more than noise, else None.
    """
    if before is None or after is None:
        return None
    if not (
        math.isfinite(after)
        and before >= 0
        and after > _QUALITY_WORSE_FACTOR * before
        and after > _QUALITY_WORSE_MIN
    ):
        return None
    return (
        "quality_worse: the part of the merit without the floors got worse, from "
        f"{before:.4g} to {after:.4g}, while the run worked on the floors. The "
        "handle now holds this lens: check it against a saved copy or your earlier "
        "numbers before you rely on it. Tell the user."
    )


def _variable_label(var: Any) -> str:
    """The name of one problem variable in a gate detail.

    ``<type> on surface <s>``, plus ``", coeff <c>"`` for an
    ``asphere_coeff``; the numbers are those the variable was added with.
    """
    label = f"{var.type} on surface {var.kwargs.get('surface_number')}"
    if var.type == "asphere_coeff":
        label += f", coeff {var.kwargs.get('coeff_number')}"
    return label


def _opt_gates(
    problem: OptimizationProblem,
    lens: Optic,
    positions: Sequence[Optic] = (),
    names: Sequence[str] = (),
    moving: Sequence[int] = (),
) -> list[dict[str, Any]]:
    """The three dry-run gates of ``optimize``.

    ``merit_finite`` asks Optiland's own start check: in a dry run its
    ``ConfigurationError`` and every other failure of the start evaluation
    are a gate result, not a refusal. ``variables_move_merit`` is taken only
    when the start is finite, and fails when a Jacobian column is exactly
    zero, the variable being inert for this merit or its finite-difference
    step breaking the trace. ``stop_free`` is a warning only: it never fails
    the run, and its detail is the ``stop_frozen`` text.

    Args:
        problem: The final, batched problem, built on the copy.
        lens: The deep copy the problem was built on; the Jacobian disturbs
            it, so the session's lens must never come here.
        positions: On a zoom the lenses of all positions, ``lens`` first.
        names: Their names.
        moving: The surfaces of the gaps that move; a thickness variable on one
            is named with the position of its lens.

    Returns:
        The gate rows ``{gate, status, detail}`` in the order above, with
        ``status`` one of ``"pass"``, ``"fail"`` and ``"warn"`` (only
        ``stop_free`` warns) and ``detail`` null on a pass.
    """
    gates: list[dict[str, Any]] = []

    def label(var: Any) -> str:
        text = _variable_label(var)
        if var.type == "thickness" and var.kwargs.get("surface_number") in moving:
            text += next(
                f" at {name}"
                for view, name in zip(positions, names, strict=True)
                if view is var.optic
            )
        return text

    try:
        check_initial_point(problem, problem.residual_vector())
    except ConfigurationError as exc:
        gates.append({"gate": "merit_finite", "status": "fail", "detail": str(exc)})
    except Exception as exc:  # noqa: BLE001 - a gate reports, it does not raise
        detail = f"Could not evaluate the start: {type(exc).__name__}: {exc}"
        gates.append({"gate": "merit_finite", "status": "fail", "detail": detail})
    else:
        gates.append({"gate": "merit_finite", "status": "pass", "detail": None})
        with _fail_as("the variable check was refused"):
            x0 = np.array([_scalar(v.value) for v in problem.variables], dtype=float)
            jacobian = np.asarray(FiniteDiffEvaluator(problem).jacobian(x0))
            norms = np.linalg.norm(jacobian, axis=0)
            inert = [
                label(var)
                for var, norm in zip(problem.variables, norms, strict=True)
                if norm == 0.0
            ]
        if inert:
            reason = (
                "no effect on the merit (inert, or its finite-difference "
                "step breaks the trace): "
            )
            gates.append(
                {
                    "gate": "variables_move_merit",
                    "status": "fail",
                    "detail": reason + ", ".join(inert),
                }
            )
        else:
            gates.append(
                {"gate": "variables_move_merit", "status": "pass", "detail": None}
            )
    with _fail_as("the stop position could not be checked"):
        frozen = _stop_frozen(problem, lens, tuple(positions))
    gates.append(
        {
            "gate": "stop_free",
            "status": "warn" if frozen else "pass",
            "detail": frozen or None,
        }
    )
    return gates


def _float_coefficients(lens: Optic) -> None:
    """Make every aspheric coefficient of a lens a float, in place.

    A coefficient variable writes into the coefficients it finds, so whole
    numbers become floats first: an integer array would not keep the decimals.
    """
    for surface in lens.surfaces:
        geometry = surface.geometry
        if type(geometry) is EvenAsphere:
            geometry.coefficients = [_scalar(c) for c in geometry.coefficients]


def _one_side(
    radius: float, low: float | None, high: float | None
) -> tuple[bool, float | None, float | None]:
    """Cut the bounds of a radius variable to one side of 0.

    Args:
        radius: The radius of the surface now, in mm.
        low: The caller's min in mm, or None.
        high: The caller's max in mm, or None.

    Returns:
        ``(negative, low, high)``: the side the radius is kept on and the bounds
        with a bound on the other side of 0 made 0. Without bounds the radius is
        open on both sides and ``negative`` is False.
    """
    if low is None and high is None:
        return False, None, None
    if low is not None and low >= 0:
        negative = False
    elif high is not None and high <= 0:
        negative = True
    else:
        negative = radius < 0
    if negative:
        return negative, low, None if high is None else min(high, 0.0)
    return negative, None if low is None else max(low, 0.0), high


def _add_variable(
    problem: OptimizationProblem,
    lens: Optic,
    row: dict[str, Any],
    curvature: bool = False,
) -> None:
    """Add one row of ``_opt_variables`` to the problem as a variable of ``lens``.

    Args:
        problem: The problem.
        lens: The lens of the variable.
        row: One row of ``_opt_variables``.
        curvature: Whether a radius variable is optimized as its curvature, with
            its bounds cut to one side of 0; a radius of 0 stays Optiland's plain
            variable, and so does every other type.
    """
    extra: dict[str, Any] = {"surface_number": row["surface"]}
    if row["coeff"] is not None:
        extra["coeff_number"] = row["coeff"]
    low, high = row["min"], row["max"]
    try:
        if curvature and row["type"] == "radius":
            radius = _scalar(lens.surfaces[row["surface"]].geometry.radius)
            if radius != 0:
                negative, low, high = _one_side(radius, low, high)
                extra["scaler"] = CurvatureScaler(negative)
        if low is not None:
            extra["min_val"] = low
        if high is not None:
            extra["max_val"] = high
        problem.add_variable(lens, row["type"], **extra)
    except Exception as exc:
        raise refuse(
            Refusal.BAD_INPUT,
            f"could not make surface {row['surface']} a {row['type']} "
            f"variable: {type(exc).__name__}: {exc}",
            fix="check the variable against what that surface holds and call again",
        ) from exc


def _link_path(row: dict[str, Any]) -> str:
    """The attribute a pickup follows for one variable, as Optiland names it."""
    if row["type"] == "asphere_coeff":
        surface, coeff = row["surface"], row["coeff"]
        return f"surfaces.surfaces[{surface}].geometry.coefficients[{coeff}]"
    return "radius" if row["type"] == "reciprocal_radius" else row["type"]


def _add_operand(problem: OptimizationProblem, lens: Optic, op: dict[str, Any]) -> None:
    """Add one row of ``_opt_operands`` to the problem, bound to ``lens``."""
    problem.add_operand(
        operand_type=op["name"],
        target=op["target"],
        min_val=op["min"],
        max_val=op["max"],
        weight=op["weight"],
        input_data={"optic": lens, **op["inputs"]},
    )


def _color_rows(
    problem: OptimizationProblem, lens: Optic, merit: dict[str, Any] | None
) -> None:
    """Add the lateral color rows that go with a "wavefront" default merit.

    Optiland's wavefront merit measures each color against its own reference, so
    a shift of the image from color to color is not in it. A shift d is a tilt
    of d / (4 N color) waves RMS over a round pupil, and each row is weighted to
    count as that tilt does beside the merit's own rows. There is one per field
    off the axis, per color beside the primary and per axis the field leaves,
    which takes the lens as rotationally symmetric: small tilts are not counted.
    A row that cannot be weighted or has no finite value is left out by itself.
    Each row is a ``LateralColorBlock`` of its own, not an operand; its value at
    the start is read through the ``lateral_color`` operand.

    N is the lens's F-number, frozen for the run: the paraxial one at infinity,
    and the working one for an object at a finite distance, or the paraxial one
    where the lens has no working one, so that no row is lost. A chief ray that is
    blocked but traced counts.

    Args:
        problem: The problem the rows are added to.
        lens: The lens of the problem, at the start of the run.
        merit: The default merit, as ``_opt_default_merit`` returned it, or None.
            Nothing is added unless its kind is "wavefront".
    """
    if merit is None or merit["kind"] != "wavefront":
        return
    try:
        fno = None
        if math.isfinite(design_verify.object_distance(lens)):
            with contextlib.suppress(MetricRefused):
                fno = working_fno(lens)
        if fno is None:
            fno = abs(_scalar(lens.paraxial.FNO()))
    except Exception:  # noqa: BLE001 - no F-number, no weight for a row
        return
    if not 0 < fno < math.inf:
        return
    operand = operand_registry.get("lateral_color")
    primary = _scalar(lens.primary_wavelength)
    wavelengths = lens.wavelengths
    primary_weight = _scalar(wavelengths.wavelengths[wavelengths.primary_index].weight)
    coords = lens.fields.get_field_coords()
    # a lens with every field on the axis has one coordinate for all of them
    for (hx, hy), field in zip(coords, lens.fields.fields, strict=False):
        hx, hy = _scalar(hx), _scalar(hy)
        for wave in wavelengths.wavelengths:
            color = _scalar(wave.value)
            if abs(color - primary) <= _SAME_COLOR_UM:
                continue
            for axis, at, v in (("x", hx, field.vx), ("y", hy, field.vy)):
                if at == 0:
                    continue
                field_weight = _scalar(field.weight)
                color_weight = _scalar(wave.weight)
                room = 1.0 - _scalar(v)
                needed = (field_weight, color_weight, primary_weight, color, room)
                if not all(0 < number < math.inf for number in needed):
                    continue
                inputs = {
                    "Hx": hx,
                    "Hy": hy,
                    "wavelength": color,
                    "axis": axis,
                }
                try:
                    value = _scalar(operand(optic=lens, **inputs))
                except Exception:  # noqa: BLE001 - this row is left out
                    continue
                if not math.isfinite(value):
                    continue
                try:
                    weight = merit["weight"] * math.sqrt(field_weight * color_weight)
                    weight = float(weight * room * 250 / (fno * color))
                except (ZeroDivisionError, OverflowError):  # fno * color can be 0
                    continue
                if not 0 < weight < math.inf:
                    continue
                problem.add_residual_block(
                    LateralColorBlock(lens, weight=weight, **inputs)
                )


def _check_start(problem: OptimizationProblem) -> None:
    """Refuse a problem whose start Optiland cannot evaluate.

    Raises:
        ValueError: ``[optic_refused]``.
    """
    try:
        residuals = problem.residual_vector()
        check_initial_point(problem, residuals)
    except ConfigurationError as exc:
        raise refuse(Refusal.OPTIC_REFUSED, str(exc), fix=_START_CHECK_FIX) from exc
    except Exception as exc:
        raise refuse(
            Refusal.OPTIC_REFUSED,
            f"Could not evaluate the start: {type(exc).__name__}: {exc}",
            fix=_START_CHECK_FIX,
        ) from exc


def _require_na_scope(lens: Optic, start: float) -> None:
    """Refuse an ``objectNA`` lens that is outside the scope of the checks.

    Raises:
        ValueError: ``[unsupported_system]`` for a lens without an object surface
            or with fewer than two surfaces, an object distance not above 0, an
            object at infinity, another medium than air in object space, or an NA
            that is not above 0 and below 1.
    """
    why = distance = None
    if lens.object_surface is None:
        why = "the lens has no object surface"
    elif len(lens.surfaces) < 2:
        why = "the lens has fewer than two surfaces"
    elif not (distance := design_verify.object_distance(lens)) > 0.0:
        why = f"the object distance is {distance:g} mm; it must be above 0"
    elif math.isinf(distance):
        why = "objectNA needs an object at a finite distance"
    elif not design_verify.in_air(lens, lens.object_surface.material_post):
        why = "objectNA needs air in object space"
    elif not 0 < start < 1:
        why = f"the objectNA value {start:g} must be above 0 and below 1"
    if why is not None:
        raise refuse(Refusal.UNSUPPORTED_SYSTEM, f"{why}.")


def _made_no_step(outcome: OptimizeOutcome) -> bool:
    """Whether a run passed without one accepted step, and no STOP ended it.

    Args:
        outcome: The outcome of one optimize run.

    Returns:
        True for such a run.
    """
    return (
        outcome.verdict == "pass"
        and outcome.iterations == 0
        and outcome.stop_reason != "cancelled"
    )


def _starts_outside_bounds(problem: OptimizationProblem) -> bool:
    """Whether a variable stands outside its bounds, as Optiland will clip it.

    Both are read scaled. Call it before the run.

    Args:
        problem: The problem of the run.

    Returns:
        True when one variable is under its min or over its max.
    """
    for variable in problem.variables:
        value = _scalar(variable.value)
        low, high = variable.bounds
        if (low is not None and value < _scalar(low)) or (
            high is not None and value > _scalar(high)
        ):
            return True
    return False


def _no_step_warnings(
    outcome: OptimizeOutcome, moved: bool, lost_steps: bool = False
) -> list[str]:
    """Return the ``no_step`` text of a passing run with no step, else nothing.

    A run that STOP ended has ``run_stopped`` instead.

    Args:
        outcome: The outcome of one optimize run outside a ramp.
        moved: Whether a variable started outside its bounds.
        lost_steps: ``_Pass.lost_steps``: the call did accept steps.

    Returns:
        One warning, or none.
    """
    if lost_steps or not _made_no_step(outcome):
        return []
    lens = (
        "Only variables that started outside their bounds were moved to the bound."
        if moved
        else "The lens is unchanged."
    )
    return [
        f"no_step: the optimizer accepted no step ({outcome.stop_reason}). {lens} "
        "The lens may be at its best for these variables and this merit, the budget "
        "may have ended before the first step, or no trial made it better: a dry run "
        "names variables without effect. Tell the user."
    ]


def _changed_the_lens(outcome: OptimizeOutcome, moved: bool) -> bool:
    """Whether a run is kept and left the lens other than it was.

    Args:
        outcome: The outcome of one optimize run.
        moved: Whether a variable started outside its bounds, which Optiland
            moves to the bound without a step.
    """
    if outcome.verdict != "pass":
        return False
    if outcome.iterations == 0:
        return moved and not outcome.stopped_at_start
    return outcome.iterations is not None


def _clear_flat_conics(
    lens: Optic, rows: list[dict[str, Any]], curvature: bool = False
) -> None:
    """Set the conic to 0 where a variable of a curvature ended flat.

    Those are ``reciprocal_radius``, and ``radius`` when ``curvature``. A
    curvature that ended at 0 is a flat surface, where a conic has no effect, so
    the verdict stands.

    Args:
        lens: The lens of the run.
        rows: The variables, as ``_opt_variables`` returned them.
        curvature: Whether the radius variables were curvatures too (see
            ``_add_variable``).
    """
    kinds = ("reciprocal_radius", "radius") if curvature else ("reciprocal_radius",)
    with _fail_as("the flat surfaces could not be cleared of a conic"):
        for row in rows:
            if row["type"] not in kinds:
                continue
            geometry = lens.surfaces[row["surface"]].geometry
            if hasattr(geometry, "k") and math.isinf(_scalar(geometry.radius)):
                lens.updater.set_conic(0.0, row["surface"])


def _position_readings(
    problem: OptimizationProblem, views: list[Optic], surfaces: Sequence[int]
) -> list[dict[str, Any]]:
    """Read what ``optimize`` tells of each position, as the lenses stand now.

    Args:
        problem: The problem of the run, whose rows each belong to one of the
            lenses.
        views: The position lenses, position 0 first.
        surfaces: The moving surfaces.

    Returns:
        One ``{efl, merit, gaps}`` per position. The merit is the sum of the
        squared rows of that position; ``gaps`` maps the surface number as text
        to the gap in mm. A value that cannot be read, or is not finite, is None.
    """

    def read(call: Callable[[], Any]) -> float | None:
        try:
            return _maybe_finite(_scalar(call()))
        except Exception:  # noqa: BLE001 - a number that cannot be read is null
            return None

    merits: list[float | None] = [None] * len(views)
    try:
        squares = np.ravel(be.to_numpy(problem.residual_vector())) ** 2
        operands = problem.operands.operands
        owners = [op.input_data["optic"] for op in operands]
        totals = [0.0] * len(views)
        for i, view in enumerate(views):
            totals[i] = sum(
                float(squares[j]) for j, owner in enumerate(owners) if owner is view
            )
        # the rows of the blocks follow the operands, block by block
        start = len(owners)
        for block in problem.residual_blocks:
            stop = start + block.size()
            index = next(i for i, view in enumerate(views) if view is block.optic)
            totals[index] += float(np.sum(squares[start:stop]))
            start = stop
        merits = [_maybe_finite(total) for total in totals]
    except Exception:  # noqa: BLE001 - a report only; the run has its own verdict
        pass
    return [
        {
            "efl": read(view.paraxial.f2),
            "merit": merit,
            # as stored, as _StepObserver reads them: a difference of positions
            # can read a hair under a bound that the gap stands on
            "gaps": {
                str(s): read(functools.partial(getattr, view.surfaces[s], "thickness"))
                for s in surfaces
            },
        }
        for view, merit in zip(views, merits, strict=True)
    ]


def _merit_now(
    which: str,
    stored: Optic,
    zoom: Zoom | None,
    ops: list[dict[str, Any]],
    merit: dict[str, Any] | None,
    colors: list[tuple[int, float, float, float, str, float]],
) -> dict[str, Any] | None:
    """Read what each row of ``optimize`` reads and holds of the merit.

    The rows are read on copies of the lens that stands, in a problem of its own
    with the given operands and the default merit, without variables and floors.

    Args:
        which: The word for ``lens``: "start", "kept" or "restored".
        stored: The lens under the handle; it is not changed.
        zoom: Its table on a zoom, or None.
        ops: The operands, as ``_spot_patterns`` returned them.
        merit: The default merit, as ``_opt_default_merit`` returned it.
        colors: The lateral color rows of the run's problem, as ``(position, Hx,
            Hy, wavelength, axis, weight)``.

    Returns:
        The ``merit_now`` of the answer, or None when the merit cannot be read
        or is not finite.
    """

    def short(number: float, digits: int = 6) -> float:
        # + 0.0 turns -0.0 into 0.0
        return float(f"{number:.{digits}g}") + 0.0

    try:
        if zoom is None:
            views = [copy.deepcopy(stored)]
        else:
            views = [position_lens(stored, zoom, i) for i in range(len(zoom.names))]
        problem = OptimizationProblem(batching=False)
        places: list[tuple[int, int]] = []
        for position, view in enumerate(views):
            for index, op in enumerate(ops):
                if op["position"] in (None, position):
                    _add_operand(problem, view, op)
                    places.append((index, position))
        if merit is not None:
            for position, view in enumerate(views):
                factor = 1.0 if zoom is None else merit["position_weights"][position]
                problem.add_default_merit(
                    view,
                    kind=merit["kind"],
                    rings=merit["rings"],
                    arms=merit["arms"],
                    weight=merit["weight"] * factor,
                )
        for position, *row, weight in colors:
            problem.add_residual_block(
                LateralColorBlock(views[position], *row, weight=weight)
            )
        problem.enable_batching()
        with np.errstate(over="ignore"):
            squares = np.ravel(be.to_numpy(problem.residual_vector())) ** 2
            total = float(np.sum(squares))
        if not math.isfinite(total):
            return None

        def share(square: Any) -> float:
            return short(100.0 * (float(square) / total), 3) if total else 0.0

        # (broken, squared residual, index, position, the row as told)
        rows: list[tuple[bool, float, int, int, dict[str, Any]]] = []
        # the operands come first in the residuals, in the order added
        operands = problem.operands.operands[: len(places)]
        for (index, position), operand, square in zip(
            places, operands, squares[: len(places)], strict=True
        ):
            op = ops[index]
            value = None
            with contextlib.suppress(Exception):
                value = _maybe_finite(_scalar(operand.value))
            low, high = op["min"], op["max"]
            broken = value is None or (
                (low is not None and value < low) or (high is not None and value > high)
            )
            told: dict[str, Any] = {"index": index, "name": op["name"]}
            if zoom is not None:
                told["position"] = position
            told["value"] = None if value is None else short(value)
            for key in ("target", "min", "max"):
                if op[key] is not None:
                    told[key] = op[key] + 0.0
            told["weight"] = op["weight"]
            told["share_pct"] = share(square)
            rows.append((broken, float(square), index, position, told))
        left_out = 0
        if len(rows) > _MERIT_ROWS:
            # the broken ones first, then by their square
            rows.sort(key=lambda row: (not row[0], -row[1], row[2], row[3]))
            kept = max(_MERIT_ROWS, sum(row[0] for row in rows))
            left_out = len(rows) - kept
            rows = rows[:kept]
        rows.sort(key=lambda row: (row[2], row[3]))
        answer: dict[str, Any] = {
            "lens": which,
            "share_of": _MERIT_SHARE_OF,
            "total": short(total),
            "rows": [row[4] for row in rows],
        }
        if merit is not None:
            answer["default_merit_pct"] = share(np.sum(squares[len(places) :]))
        if left_out:
            answer["rows_left_out"] = left_out
        return answer
    except Exception:  # noqa: BLE001 - a report only; the run has its own verdict
        return None


_STOP_FILLED = "with the real stop filled, some rays do not get through this lens"


_VERIFIES = "the lens verifies"
_SHAPE_HEADS = ("edge_rim:", "stop_in_glass:")


def _of_shape(text: str, names: Sequence[str]) -> bool:
    """Whether a warning is one on the shape; on a zoom behind one of ``names``."""
    heads = _SHAPE_HEADS
    if names:
        heads = tuple(f"{name}: {head}" for name in names for head in heads)
    return text.startswith(heads)


def _rim_unchecked(reason: str) -> str:
    """The ``rim`` warning of a kept lens that could not be checked at the rim."""
    return (
        "rim: the lens could not be checked at its mounting rim: "
        f"{reason.rstrip('.')}. Run verify_lens. Tell the user."
    )


def _floors_to_send(floors: dict[str, float] | None, grows: str) -> str:
    """The ``floors`` that stood, as ``optimize`` takes them, X for ``grows``."""
    shown = {key: f"{value:.4g}" for key, value in (floors or {}).items()}
    shown[grows] = "X"
    pairs = ", ".join(f'"{key}": {value}' for key, value in shown.items())
    return f"floors={{{pairs}}}"


def _rim_note(
    report: dict[str, Any], floors: dict[str, float] | None = None
) -> tuple[str | None, bool]:
    """The ``rim`` warning of a kept lens, from what ``verify_lens`` says of it.

    Args:
        report: The answer of ``verify_lens``, plain or of a zoom.
        floors: The floors of the run that was kept, or None without.

    Returns:
        The warning, or None when the lens passes, and whether the lens fails.
        The warning gives the first failing check, on a zoom with its position's
        name, and the next step by its kind. A lens that is refused is not shown
        to fail: its warning says that it could not be checked, with the words of
        the first check that was not evaluated.
    """
    verdict = report["verdict"]
    if verdict == "pass":
        return None, False
    parts = report.get("positions", [report])
    part = next(p for p in parts if p["verdict"] == verdict)
    where = f"{part['name']}: " if "positions" in report else ""
    status = "fail" if verdict == "fail" else "not_evaluated"
    check = next(c for c in part["checks"] if c["status"] == status)
    name, why = check["name"], check["why"]
    if verdict != "fail":
        return _rim_unchecked(where + why), False
    # a face that cannot be made has the name of an edge, but not these words
    edge = " <= 0 " in why
    floor = None
    if edge and name.startswith("edge_thickness_air_s"):
        floor = "min_edge_air"
    elif edge and name.startswith("edge_thickness_s"):
        floor = "min_edge_glass"
    step = "Run verify_lens after a change."
    if floor == "min_edge_air" and where:
        step = (
            "A zoom takes no min_edge_air yet: make that gap larger (set_zoom for "
            "a gap that moves, else set_surface), or run optimize again with "
            f"{_floors_to_send(floors, 'min_center_air')}, X larger than the air "
            "on axis now and than the min_center_air that stood, with the gap as a "
            "variable; then verify_lens."
        )
    elif floor is not None:
        step = (
            f"Run optimize again with {_floors_to_send(floors, floor)}, then "
            "verify_lens. Floors hold edges at the beam, where this edge is larger "
            "than at the rim: take X larger than it is there, and larger again if "
            "this warning comes back."
        )
    return (
        "rim: the lens is sound at the beam, not at its mounting rim: "
        f"{where}{why}. {step} Tell the user.",
        True,
    )


def _say_at_beam(entry: dict[str, Any]) -> None:
    """Make ``why`` of an answer say that the lens verifies at the beam only."""
    at_beam = f"{_VERIFIES} at the beam, not at the rim"
    entry["why"] = entry["why"].replace(_VERIFIES, at_beam, 1)


def _optimize_answer(
    handle: str,
    outcome: OptimizeOutcome,
    floors: dict[str, float] | None,
    warns: list[str],
    readback: dict[str, Any],
    aiming: str,
    lost_steps: bool = False,
) -> dict[str, Any]:
    """Return the answer of a real run of ``optimize``.

    ``aiming`` is the ray aiming mode of the lens: with real aiming, ``why`` of
    a run thrown away for rays that do not get through says so. ``lost_steps``
    is ``_Pass.lost_steps``: the call did accept steps.
    """
    why = outcome.why
    lost = {"trace_error", "trace_nonfinite"}
    if aiming != "paraxial" and lost.intersection(outcome.failed_checks):
        # before the end of ``why``; a position name may hold "; restore" itself
        if why.endswith("; restored"):
            cut = why.rfind("; restored")
        else:
            cut = why.rfind("; restore incomplete: ")
        cut = len(why) if cut < 0 else cut
        why = f"{why[:cut]}; {_STOP_FILLED}{why[cut:]}"
    merit_before = _maybe_finite(outcome.merit_before)
    merit_after = _maybe_finite(outcome.merit_after)
    return {
        "handle": handle,
        "verdict": outcome.verdict,
        "why": f"no step was accepted; {why}"
        if _made_no_step(outcome) and not lost_steps
        else why,
        "merit_before": merit_before,
        "merit_after": merit_after,
        "quality_before": _maybe_finite(outcome.quality_before),
        "quality_after": _maybe_finite(outcome.quality_after),
        "gain_pct": _gain_pct(merit_before, merit_after),
        "stop_reason": outcome.stop_reason,
        "budget_reached": outcome.budget_reached,
        "iterations": outcome.iterations,
        "evaluations": outcome.evaluations,
        "run_time_s": _maybe_finite(outcome.run_time_s),
        "optimizer_message": outcome.optimizer_message,
        "floors": floors,
        "warnings": warns,
        "restored": outcome.verdict != "pass",
        "readback": readback,
    }


def _optimize_record(
    arguments: dict[str, Any], answer: dict[str, Any]
) -> dict[str, Any]:
    """Return what the file of a kept ``optimize`` run tells of the call.

    Args:
        arguments: Every argument but ``handle`` and ``dry_run``.
        answer: The answer of the run.
    """
    keys = (
        "stop_reason",
        "run_time_s",
        "warnings",
        "merit_before",
        "merit_after",
        "quality_before",
        "quality_after",
        "iterations",
        "floors",
    )
    return {
        "tool": "optimize",
        "arguments": arguments,
        **{key: answer[key] for key in keys},
        **({"stages": answer["stages"]} if "stages" in answer else {}),
    }


def _maybe_finite(value: Any) -> float | None:
    """Return ``value`` as a finite float, or None when it is absent or not one."""
    return None if value is None else _finite_or_none(value)


def _gain_pct(before: float | None, after: float | None) -> float | None:
    """Return the percent the merit fell, or None when either merit is unusable.

    Args:
        before: The merit before the run, already finite or None.
        after: The merit after the run, already finite or None.

    Returns:
        None when either merit is missing or non-finite, when the ratio
        overflows, or when nothing was there to gain; else
        ``100 * (before - after) / before``.
    """
    if before is None or after is None:
        return None
    if before == 0:
        return 0.0
    return _finite_or_none(100.0 * (before - after) / before)


def _is_int(value: Any) -> bool:
    """True for a whole number. A ``bool`` is an ``int`` subclass, so not one."""
    return type(value) is int


def _is_str(value: Any) -> bool:
    """True for a string."""
    return type(value) is str


def _is_hex(value: Any) -> bool:
    """True for the 64 lowercase hex digits of a sha256."""
    return _is_str(value) and _SHA_RE.fullmatch(value) is not None


def _is_label(value: Any) -> bool:
    """True for a label that fits the grammar, or for ``None``."""
    if value is None:
        return True
    return _is_str(value) and _LABEL_RE.fullmatch(value) is not None


def _same_keys(value: Any, keys: Sequence[str]) -> bool:
    """True when ``value`` is a dict holding exactly ``keys``, no more."""
    return isinstance(value, dict) and set(value) == set(keys)


def _is_link(path: Path, info: os.stat_result) -> bool:
    """True when ``path`` is a symbolic link, or, on Windows, a junction.

    The probe is the caller's ``os.lstat`` result, so this asks the kernel
    once. ``st_reparse_tag`` catches a junction on a Python without
    ``Path.is_junction`` (the attribute arrived in 3.12, the project floor is
    3.11), where ``lstat`` reports the junction as the directory it is.
    """
    if stat.S_ISLNK(info.st_mode):
        return True
    tag = getattr(info, "st_reparse_tag", 0)
    if tag and tag == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1):
        return True
    return hasattr(Path, "is_junction") and path.is_junction()


def _no_constant(value: str) -> float:
    """Refuse the three JSON constants a manifest may not hold.

    Passed to ``json.loads`` as ``parse_constant``: it is called for ``NaN``,
    ``Infinity`` and ``-Infinity``, and a manifest holding any of them is
    malformed rather than generously read.
    """
    raise ValueError(f"'{value}' is not a number a manifest may hold")


def _store_fix(rel: str) -> str:
    """The remedy for a store path no caller chose."""
    return f"remove or rename what blocks '{rel}' under the server's root"


def _store_name(value: Any) -> str:
    """Return the validated design name, or refuse it.

    The grammar is lowercase only, so two designs cannot end up sharing one
    manifest or one keeper by differing in case, and no name may be a stem
    Windows reserves for its own devices.
    """
    if not _is_str(value) or _NAME_RE.fullmatch(value) is None:
        raise refuse(
            Refusal.BAD_INPUT,
            "name must be 1 to 64 lowercase letters, digits, '_' or '-', "
            f"starting with a lowercase letter or digit, got {value!r}.",
        )
    if value.lower() in _RESERVED_STEMS:
        raise refuse(
            Refusal.BAD_INPUT,
            f"name {value!r} is a stem Windows reserves for its own devices.",
            fix="name the design something other than con, prn, aux, nul, "
            "com1-com9 or lpt1-lpt9",
        )
    return value


def _store_label(value: Any) -> str | None:
    """Return the validated label, or refuse it.

    The grammar carries no underscore, so the file name the label appears in
    always parses back into the name, the seq and the label.
    """
    if value is None:
        return None
    if not _is_str(value) or _LABEL_RE.fullmatch(value) is None:
        raise refuse(
            Refusal.BAD_INPUT,
            "label must be null or 1 to 32 lowercase letters, digits or '-', "
            f"starting with a lowercase letter or digit, got {value!r}.",
        )
    return value


def _store_seq(value: Any) -> int:
    """Return the validated ``seq`` of ``promote_best``, or refuse it."""
    if not _is_int(value):
        raise refuse(
            Refusal.BAD_INPUT,
            f"seq must be a whole number of 1 or more, got {value!r}.",
        )
    if value < 1:
        raise refuse(Refusal.OUT_OF_RANGE, f"seq must be 1 or more, got {value}.")
    return value


def _store_parent_seq(value: Any) -> int | None:
    """Return the validated ``parent_seq`` of ``save_candidate``, or refuse it."""
    if value is None:
        return None
    if not _is_int(value):
        raise refuse(
            Refusal.BAD_INPUT,
            f"parent_seq must be null or a whole number, got {value!r}.",
        )
    if value < 1:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"parent_seq must be 1 or more, got {value}.",
        )
    return value


def _candidate_filename(name: str, seq: int, label: str | None) -> str:
    """The name of a candidate's file inside the store folder.

    The path is derived from the validated ``name``, the row's ``seq`` and the
    row's ``label`` and from nothing else, so a manifest can never point at a
    file of its own choosing. ``seq`` is padded to three
    digits and keeps its own digits beyond 999.
    """
    suffix = "" if label is None else f"_{label}"
    return f"{name}_{seq:03d}{suffix}.json"


def _manifest_filename(name: str) -> str:
    """The name of a design's manifest inside the store folder."""
    return f"{name}.manifest.json"


def _best_filename(name: str) -> str:
    """The name of a design's keeper, which lives at the root itself."""
    return f"BEST_{name}.json"


def _manifest_bytes(name: str, rows: list[dict[str, Any]], rel: str) -> bytes:
    """The bytes a manifest is written as.

    A row read from a file can hold a string JSON allows but UTF-8 does not
    (a lone surrogate), and the manifest is written without escapes; such a
    file is a failed manifest write, so it is refused here as
    ``[write_failed]`` rather than escaping as a bare codec error. Any other
    exception the encoder or the codec raises is the same failed write and
    gets the same coded refusal.
    """
    try:
        text = json.dumps(
            {"name": name, "rows": rows},
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
        )
        return text.encode("utf-8")
    except Exception as exc:
        raise refuse(
            Refusal.WRITE_FAILED,
            f"Could not write '{rel}': {exc}",
            fix=_store_fix(rel),
        ) from exc


def _validate_manifest(data: Any, name: str, rel: str) -> list[dict[str, Any]]:
    """Return the rows of a manifest, or refuse the file.

    The shape is checked to the letter. The manifest is the only source of
    truth for the seq numbers and the verdicts, and a candidate's file name is
    derived from a row, so a file that differs from the schema in any way
    is refused: a row that could be anything is a row that could name a file
    the tool was never meant to copy.

    Args:
        data: The parsed manifest.
        name: The design the manifest belongs to; the file must agree.
        rel: The manifest's root-relative path, for the message.

    Returns:
        The rows, in the order they stand, as plain JSON-shaped dicts.
    """

    def bad(why: str) -> ValueError:
        return refuse(
            Refusal.OPTIC_REFUSED,
            f"the manifest '{rel}' cannot be read: {why}",
            fix=_STORE_READ_FIX,
        )

    if not _same_keys(data, _CAND_MANIFEST_KEYS):
        raise bad("the top level is not an object of 'name' and 'rows'")
    if data["name"] != name:
        raise bad(f"its 'name' is not {name!r}")
    rows = data["rows"]
    if not isinstance(rows, list):
        raise bad("'rows' is not a list")
    seen: list[int] = []
    for position, row in enumerate(rows):
        where = f"row {position}"
        if not _same_keys(row, _CAND_ROW_KEYS):
            raise bad(f"{where} is not an object of the seven candidate keys")
        seq = row["seq"]
        if not _is_int(seq) or seq < 1:
            raise bad(f"{where} has no whole-number seq of 1 or more")
        if seen and seq <= seen[-1]:
            raise bad(f"{where} does not follow the seq before it")
        if not _is_hex(row["sha256"]):
            raise bad(f"{where} has a sha256 that is not 64 lowercase hex")
        if not _is_label(row["label"]):
            raise bad(f"{where} has a label outside the label grammar")
        parent = row["parent_seq"]
        if parent is not None and (not _is_int(parent) or parent not in seen):
            raise bad(f"{where} has a parent_seq that is not an earlier seq")
        verify = row["verify"]
        if not _same_keys(verify, _CAND_VERIFY_KEYS):
            raise bad(f"{where} has no 'verify' of 'verdict' and 'why'")
        if not all(_is_str(value) for value in verify.values()):
            raise bad(f"{where} has a 'verify' that is not two strings")
        grade = row["grade"]
        if grade is not None:
            if not _same_keys(grade, _CAND_GRADE_KEYS):
                raise bad(f"{where} has no 'grade' of the four grade keys")
            verdict = grade["verdict"]
            why = grade["why"]
            criteria = grade["criteria_path"]
            if not all(_is_str(field) for field in (verdict, why, criteria)):
                raise bad(f"{where} has a 'grade' of three strings and a hex")
            if not _is_hex(grade["criteria_sha256"]):
                raise bad(f"{where} has a criteria_sha256 that is not hex")
        promoted = row["promoted"]
        if promoted is not None:
            if not _same_keys(promoted, _CAND_PROMOTED_KEYS):
                raise bad(f"{where} has a promoted record of the wrong keys")
            if not isinstance(promoted["forced"], bool):
                raise bad(f"{where} has a promoted record with no bool forced")
            reason = promoted["reason"]
            if reason is not None and not _is_str(reason):
                raise bad(f"{where} has a promoted record with a bad reason")
        seen.append(seq)
    return rows


def _refusal_code(exc: BaseException) -> str | None:
    """Return the refusal code of a refusal of ours, or ``None``.

    Args:
        exc: Whatever a tool body raised.

    Returns:
        The code between the brackets of ``"[code] problem. Fix: remedy"``,
        when the exception is a ``ValueError`` opening with a code this repo
        knows; ``None`` for anything else, an uncoded ``ValueError`` from
        Optiland included. The watch event of a refused call carries it.
    """
    if not isinstance(exc, ValueError):
        return None
    text = str(exc)
    if not _is_refusal_text(text):
        return None
    return text[1 : text.find("]")]


def _zoom_event(
    names: Sequence[str], surfaces: Sequence[int], gaps: list[list[float]]
) -> dict[str, Any]:
    """The ``zoom`` of a ``lens`` or ``step`` event, whose lens is position 0.

    Args:
        names: The positions' names.
        surfaces: The surfaces whose gaps move.
        gaps: One thickness in mm per surface for every position.
    """
    return {
        "index": 0,
        "name": names[0],
        "positions": len(names),
        "names": list(names),
        "surfaces": list(surfaces),
        "gaps": gaps,
    }


@dataclass(frozen=True)
class _OptimizeBuild:
    """What ``optimize`` has built on its copy of a plain lens, before any run.

    Attributes:
        lens: The copy the problem is built on.
        problem: The problem, with batched evaluation enabled.
        applied: The floors in mm, or None without floors.
        added: The operands ``add_physical_constraints`` returned.
        groups: The floor rows, to judge after a run.
        floor_warnings: What dropping the dummy rows said.
        stale: Why the beam heights could not be set, or nothing.
        start_notes: The warnings of the start, in their order.
        edge_floors: Whether a floor reads the semi-apertures.
        start_heights: The semi-apertures the edge floors start at; empty
            without them.
        color_rows: ``(Hx, Hy, wavelength, axis, weight)`` of each lateral
            color row of the problem.
        left_out: The ``floor_left_out`` warning, or None.
        start_floors: With ``judge_start``, the floor warnings of the start, its
            largest shortfall and the row that has it (see ``_judge_floors``).
    """

    lens: Optic
    problem: OptimizationProblem
    applied: dict[str, float] | None
    added: list[Any]
    groups: list[_FloorRows]
    floor_warnings: list[str]
    stale: list[str]
    start_notes: list[str]
    edge_floors: bool
    start_heights: list[Any]
    color_rows: list[tuple[float, float, float, str, float]]
    left_out: str | None
    start_floors: tuple[list[str], float, _Short | None] | None


def _judge_floors(
    build: _OptimizeBuild, outcome: OptimizeOutcome
) -> tuple[list[str], float, _Short | None]:
    """Judge the floors on the lens a stage kept; it never raises.

    Args:
        build: The build of the stage; with edge floors its lens gets the sizes
            of its check.
        outcome: The outcome of the stage, a pass.

    Returns:
        The floor warnings, the largest shortfall, 0 when no row a variable can
        move is reported and infinity when one cannot be judged, and the row that
        has it, or None.
    """
    shortfalls: list[_Short] = []
    try:
        if build.edge_floors:
            sizes = outcome.sizes or {}
            for k in range(1, len(build.lens.surfaces) - 1):
                height = sizes.get(k, build.start_heights[k])
                build.lens.surfaces[k].set_semi_aperture(height)
        notes = _floor_result_warnings(build.groups, shortfalls)
    except Exception as exc:  # noqa: BLE001 - no finished lens is lost here
        why = f"{type(exc).__name__}: {exc}"
        unjudged = _Short(math.inf, None, None, None)
        text = f"floor_check_failed: the floors were not judged: {why}"
        return [text], unjudged.share, unjudged
    worst = _worst(shortfalls)
    return notes, 0.0 if worst is None else worst.share, worst


def _stands(
    start: tuple[float | None, float], lens: tuple[float | None, float]
) -> str | None:
    """Whether the lens of a stage may take the place of the start lens.

    Args:
        start: The image part of the merit (finite or None) and the largest
            floor shortfall of the start lens.
        lens: The same of the lens of a stage.

    Returns:
        ``"image"`` when its image is no worse beyond rounding, ``"floors"`` when
        only its floors are better, or None when it does not stand.
    """
    (before, short_before), (after, short_after) = start, lens
    if before is not None and after is not None and merit_no_worse(before, after):
        return "image"
    if (
        math.isfinite(short_after)
        and short_after < short_before
        and (math.isfinite(short_before) or short_after == 0)
    ):
        return "floors"
    return None


def _floor_words(how: str | None, short: float) -> str:
    """The words that begin ``why`` of a lens that stands by its floors alone.

    Args:
        how: What ``_stands`` says of the lens that stands, against the start.
        short: Its largest floor shortfall.

    Returns:
        The words with their comma, or nothing when its image lets it stand.
    """
    if how != "floors":
        return ""
    word = "less broken" if short > 0 else "repaired"
    return f"the floors are {word}, "


def _quality_text(value: float | None) -> str:
    """An image merit as ``why`` writes it."""
    value = _maybe_finite(value)
    return "not readable" if value is None else f"{value:.6g}"


def _firm_budget(
    maxiter: int,
    max_seconds: float,
    evaluations: int | None,
    seconds: float | None,
    variables: int,
    needed: int | None = None,
) -> tuple[int, float] | None:
    """What the budget leaves for the firm stage, or None when too little.

    Args:
        maxiter: The evaluations of the pass.
        max_seconds: The optimizer's seconds of the pass.
        evaluations: The evaluations the light stage used, or None when unknown.
        seconds: Its seconds, or None when unknown; an unknown use counts as the
            stage's whole share.
        variables: The number of variables; a run needs that many evaluations
            and two more for one step.
        needed: The evaluations the firm stage needs instead, as before its
            variables are measured.
    """
    if needed is None:
        needed = variables + 2
    if evaluations is None:
        evaluations = max(1, int(_LIGHT_SHARE * maxiter))
    if seconds is None:
        seconds = _LIGHT_SHARE * max_seconds
    evaluations, seconds = maxiter - evaluations, max_seconds - seconds
    if seconds < _MAX_SECONDS_RANGE[0] or evaluations < needed:
        return None
    return evaluations, seconds


def _too_few_left(result: Any, left: int, needed: int) -> bool:
    """Whether the end of a run already says that too few evaluations are left.

    Args:
        result: What the optimizer returned.
        left: The evaluations that were left before the run.
        needed: The evaluations the next run needs.
    """
    used = getattr(result, "n_evals", None)
    if not isinstance(used, numbers.Integral) or isinstance(used, bool):
        return False
    return left - used < needed


def _ends_the_call(result: Any, left: int, needed: int) -> bool:
    """Whether it is certain at the end of a run that no second pass follows.

    Args:
        result: What the optimizer returned; only a status 1 to 4 is a run that
            converged.
        left: The evaluations that were left before the run.
        needed: The evaluations a second pass needs.
    """
    status = getattr(result, "status", None)
    counted = isinstance(status, numbers.Integral) and not isinstance(status, bool)
    if counted and not 1 <= status <= 4:
        return True
    return _too_few_left(result, left, needed)


def _stage_entry(floors: str, outcome: OptimizeOutcome) -> dict[str, Any]:
    """One stage as the answer of ``optimize`` tells it."""
    return {
        "floors": floors,
        "kept": outcome.verdict == "pass",
        "stop_reason": outcome.stop_reason,
        "iterations": outcome.iterations,
        "quality_after": _maybe_finite(outcome.quality_after),
    }


@dataclass(frozen=True)
class _Staged:
    """What the two stages of one ``optimize`` came to.

    Attributes:
        outcome: One outcome for the whole call; its merits are the image part.
        lens: The lens to store, or None when the start lens stays.
        moved: Whether a stage that led to ``lens`` moved a variable onto its
            bounds.
        warnings: In the order they are said: those of the firm stage's build,
            the floor warnings of ``lens`` (else of the start lens), and
            ``floors_light``.
        stages: The answer's ``stages``.
        worst: The worst floor of ``lens`` (else of the start lens), or None
            when nothing is short.
        left_out: The ``floor_left_out`` warning of the build ``lens`` (else the
            start lens) came from, or None.
    """

    outcome: OptimizeOutcome
    lens: Optic | None
    moved: bool
    warnings: list[str]
    stages: list[dict[str, Any]]
    worst: _Short | None
    left_out: str | None = None


@dataclass(frozen=True)
class _Pass:
    """What one pass of ``optimize`` came to, its lens judged.

    Attributes:
        build: The build of the pass; it carries the notes of the start, the
            floors and the color rows.
        outcome: The outcome of the pass.
        lens: The lens of the pass once its floors are judged: the one to store
            on a pass verdict.
        moved: After two stages, whether a run that led to ``lens`` moved a
            variable onto its bounds; after one run, whether it started outside
            them, kept or not.
        warnings: The floor warnings of the pass.
        stages: The answer's ``stages``, or None for a pass of one run.
        worst: The worst floor of the lens that was judged, or None when nothing
            is short or there are no floors.
        lost_steps: Whether a second pass, joined into this one, accepted steps
            that did not lead to ``lens``.
        left_out: The ``floor_left_out`` warning of the build ``lens`` came from,
            or None.
    """

    build: _OptimizeBuild
    outcome: OptimizeOutcome
    lens: Optic
    moved: bool
    warnings: list[str]
    stages: list[dict[str, Any]] | None
    worst: _Short | None = None
    lost_steps: bool = False
    left_out: str | None = None


def _choose(
    first: _OptimizeBuild,
    light: OptimizeOutcome,
    second: _OptimizeBuild | None,
    firm: OptimizeOutcome | None,
    left_out: str | None,
    moved: tuple[bool, bool],
    stopped: bool,
    judged: dict[str, tuple[list[str], float, _Short | None]],
) -> _Staged:
    """Choose the lens that stands after the stages, and say what happened.

    Args:
        first: The build of the light stage, whose ``start_floors`` are read.
        light: Its outcome.
        second: The build of the firm stage, or None when it did not run.
        firm: Its outcome, or None when it did not run.
        left_out: Why the firm stage did not run, or None.
        moved: Whether each stage started with a variable outside its bounds.
        stopped: Whether STOP was pressed.
        judged: ``_judge_floors`` of each kept stage, by ``"light"``, ``"firm"``.
    """
    runs = [("light", first, light, moved[0])]
    if firm is not None:
        runs.append(("firm", second, firm, moved[1]))
    start_notes, start_short, start_worst = first.start_floors
    start = (_maybe_finite(light.quality_before), start_short)
    # the lenses of the stages that changed theirs, the firm one first
    candidates = [run for run in reversed(runs) if _changed_the_lens(run[2], run[3])]
    chosen = how = None
    for run in candidates:
        how = _stands(start, (_maybe_finite(run[2].quality_after), judged[run[0]][1]))
        if how is not None:
            chosen = run
            break
    last = runs[-1][2]
    # the stages that led to a candidate: the firm one started from the light lens
    # when that was kept
    target = chosen or (candidates[0] if candidates else None)
    led = [] if target is None else [target]
    if target is not None and target[0] == "firm" and light.verdict == "pass":
        led = runs
    iterations = (
        last.iterations if target is None else sum(run[2].iterations for run in led)
    )
    times = [run[2].run_time_s for run in runs if run[2].run_time_s is not None]
    counts = [run[2].evaluations for run in runs]
    stop_reason = "cancelled" if left_out == "stopped" else last.stop_reason
    if chosen is not None:
        verdict, before, after = "pass", start[0], chosen[2].quality_after
        notes = chosen[2].warnings
    elif candidates:
        verdict, before, after = "fail", start[0], target[2].quality_after
        why = (
            f"neither the image (Q {_quality_text(before)} -> "
            f"{_quality_text(after)}) nor the floors got better; restored"
        )
        notes = tuple(w for w in target[2].warnings if w.startswith(_RUN_NOTES))
    else:
        verdict, before, after = last.verdict, last.quality_before, last.quality_after
        why, notes = last.why, last.warnings
    if verdict == "pass":
        floors = ""
        if how is not None:
            floors = _floor_words(how, judged[chosen[0]][1])
        why = (
            f"{floors}quality {_quality_text(before)} -> "
            f"{_quality_text(after)}; the lens verifies"
        )
    outcome = replace(
        last,
        verdict=verdict,
        why=why,
        merit_before=before,
        merit_after=after,
        quality_before=before,
        quality_after=after,
        iterations=iterations,
        run_time_s=sum(times) if times else None,
        evaluations=None if None in counts else sum(counts),
        stop_reason=stop_reason,
        warnings=notes,
        stopped_at_start=(
            chosen is None and stop_reason == "cancelled" and not iterations
        ),
        restore_incomplete=False,
        failed_checks=last.failed_checks
        if not candidates and verdict != "pass"
        else (),
    )
    taken = None if chosen is None else chosen[0]
    converged_still = (
        firm is not None
        and firm.verdict == "pass"
        and firm.iterations == 0
        and firm.stop_reason == "converged"
    )
    said: list[str] = []
    of_lens = first  # the build whose notes are said
    if taken == "firm" or (taken == "light" and converged_still):
        of_lens = second
        said = list(second.stale)
        if second.left_out is not None:
            said.append(second.left_out)
    said += start_notes if taken is None else judged[taken][0]
    reason: str | None = None
    if taken == "light":
        if firm is None:
            reason = f"was left out: {left_out}"
        elif firm.verdict != "pass":
            reason = f"was not kept: {firm.why}"
        elif not _changed_the_lens(firm, moved[1]):
            if not (converged_still and second.left_out is None):
                reason = f"made no step ({firm.stop_reason})"
        else:
            reason = "gave no better lens than the start"
    if reason is not None:
        again = (
            "Run optimize again only if the person asks."
            if stopped or stop_reason == "cancelled"
            else "Run optimize again from here to firm them."
        )
        said.append(
            f"floors_light: the firm stage {reason}, so the floors were held "
            f"lightly; see floor_violation. {again}"
        )
    return _Staged(
        outcome=outcome,
        lens=None if chosen is None else chosen[1].lens,
        moved=chosen is not None and any(run[3] for run in led),
        warnings=said,
        stages=[_stage_entry(name, outcome) for name, _, outcome, _ in runs],
        worst=start_worst if taken is None else judged[taken][2],
        left_out=of_lens.left_out,
    )


def _judge_pass(
    original: Optic,
    build: _OptimizeBuild,
    outcome: OptimizeOutcome,
    made: _Staged | None,
    rows: list[dict[str, Any]],
    moved: bool,
    curvature: bool = False,
) -> _Pass:
    """Judge the lens of one pass, after its run.

    Args:
        original: The lens under the handle; it is not changed.
        build: The build of the pass.
        outcome: The outcome of its run.
        made: What its two stages came to, or None for one run.
        rows: The variables, as ``_opt_variables`` returned them.
        moved: Whether the run started outside its bounds; not read after two
            stages, which say it themselves.
        curvature: Whether the radius variables were curvatures.

    Returns:
        The pass, with the lens, the floor warnings and the worst floor.
    """
    applied, groups = build.applied, build.groups
    floor_warnings, edge_floors = build.floor_warnings, build.edge_floors
    start_heights = build.start_heights
    total = len(build.lens.surfaces)
    lens = build.lens
    if made is not None:
        moved = made.moved
        lens = original if made.lens is None else made.lens
    if outcome.verdict == "pass" and lens is not original:
        _clear_flat_conics(lens, rows, curvature)
    worst = None
    if made is not None:
        worst = made.worst
        floor_warnings = made.warnings
        if edge_floors and made.lens is not None:
            _store_heights(lens)
    elif applied is not None:
        if outcome.restore_incomplete:
            # the copy is not the lens under the handle
            worst = _Short(math.inf, None, None, None)
            floor_warnings = [
                *floor_warnings,
                "floor_check_failed: the floors of the lens under the "
                "handle were not checked (restore incomplete)",
            ]
        else:
            if edge_floors:
                # a kept run is judged at the sizes of its check, else at
                # the floor heights of the start: the run may have replaced
                # them
                sizes = outcome.sizes or {}
                for k in range(1, total - 1):
                    height = sizes.get(k, start_heights[k])
                    lens.surfaces[k].set_semi_aperture(height)
            # Replaces the warnings of the start: the lens that stands,
            # the result or the restored copy, is judged.
            shortfalls: list[_Short] = []
            floor_warnings = _floor_result_warnings(
                groups, shortfalls, outcome.verdict != "pass"
            )
            worst = _worst(shortfalls)
            if edge_floors and outcome.verdict == "pass":
                # the kept lens carries derived paraxial heights; a
                # failure is not said, as nothing of this run reads them
                _store_heights(lens)
    return _Pass(
        build=build,
        outcome=outcome,
        lens=lens,
        moved=moved,
        warnings=floor_warnings,
        stages=None if made is None else made.stages,
        worst=worst,
        left_out=build.left_out if made is None else made.left_out,
    )


def _second_advice(
    kept: bool, stop_reason: str, maxiter: int, max_seconds: float
) -> str:
    """What to do about a second pass that had too little budget.

    Args:
        kept: Whether the first pass was kept; from the start lens the same call
            would end the same way.
        stop_reason: ``"time_budget"`` when the time was too little, else the
            evaluations were.
        maxiter: The evaluations of the whole call.
        max_seconds: The optimizer's seconds of the whole call.

    Returns:
        The advice, or nothing when there is none.
    """
    if stop_reason == "time_budget":
        name, had, most = "max_seconds", max_seconds, _MAX_SECONDS_RANGE[1]
    else:
        name, had, most = "maxiter", maxiter, _MAX_ITER_RANGE[1]
    more = f"give more {name}" if had < most else ""
    if not kept:
        return more
    again = "call optimize again from here"
    return f"{again}, or {more}" if more else again


def _with_advice(reason: str, advice: str) -> str:
    """A reason with its advice behind a colon, or alone."""
    return f"{reason}: {advice}" if advice else reason


def _second_entry(
    kept: bool,
    why: str,
    stop_reason: str | None,
    iterations: int | None,
    evaluations: int | None,
    quality_before: float | None,
    quality_after: float | None,
) -> dict[str, Any]:
    """The ``second_pass`` object of an answer."""
    return {
        "kept": kept,
        "why": why,
        "stop_reason": stop_reason,
        "iterations": iterations,
        "evaluations": evaluations,
        "quality_before": _maybe_finite(quality_before),
        "quality_after": _maybe_finite(quality_after),
    }


def _second_budget(
    first: OptimizeOutcome,
    variables: int,
    staged: bool,
    maxiter: int,
    max_seconds: float,
) -> tuple[int, float] | dict[str, Any] | None:
    """What the first pass leaves for a second one.

    STOP, a zoom and a step of a ramp are for the caller to ask.

    Args:
        first: The outcome of the first pass.
        variables: The number of variables.
        staged: Whether the call runs in two stages.
        maxiter: The evaluations of the whole call.
        max_seconds: The optimizer's seconds of the whole call.

    Returns:
        ``(evaluations, seconds)`` when a second pass may start; the
        ``second_pass`` object when only the budget is missing; None when none
        would follow anyway.
    """
    if (
        first.stop_reason != "converged"
        or first.verdict == "refused"
        or first.evaluations is None
    ):
        return None
    evaluations = maxiter - first.evaluations
    seconds = max_seconds - (_maybe_finite(first.run_time_s) or 0.0)
    # for each run: the measuring, and one step
    runs = 2 if staged else 1
    if seconds < runs * _MAX_SECONDS_RANGE[0]:
        what, stop_reason = "time", "time_budget"
    elif evaluations < runs * (2 * variables + 3):
        what, stop_reason = "evaluations", "max_iter"
    else:
        return evaluations, seconds
    kept = first.verdict == "pass"
    advice = _second_advice(kept, stop_reason, maxiter, max_seconds)
    why = _with_advice(f"no {what} left for it", advice)
    return _second_entry(False, why, stop_reason, 0, 0, None, None)


class _Ruling(NamedTuple):
    """Which of two passes' lenses stands, and why.

    Attributes:
        stands: Whether the second one does.
        row: The row of the table that decided, 1 to 5; 0 when an image merit
            cannot be read.
        reason: Why it does not stand, or why it does when the floors decided.
    """

    stands: bool
    row: int
    reason: str | None = None


def _short_floor(short: _Short, verb: str) -> str:
    """The words for a gap that is, or was, short of a floor the caller gave."""
    return (
        f"{_gap_name(short.surface)} {verb} short of the floor of "
        f"{short.floor:.4g} mm you gave"
    )


def _second_stands(first: _Pass, second: _Pass, given: bool) -> _Ruling:
    """Say which lens stands, of a first pass and a second that may.

    Args:
        first: The first pass.
        second: The second, kept by its own run and with a step accepted.
        given: Whether the caller gave the floors; default floors do not count.

    Returns:
        The ruling.
    """
    if first.outcome.verdict != "pass":
        return _Ruling(True, 1)
    a = _maybe_finite(first.outcome.quality_after)
    b = _maybe_finite(second.outcome.quality_after)
    if a is None or b is None:
        return _Ruling(False, 0, "the image merit could not be read")
    before = first.worst if given else None
    after = second.worst if given else None
    # an unjudged floor counts as whole on the first lens, as broken on the second
    if before is not None and before.gap is None:
        before = None
    worse_floors = after is not None and (before is None or after.share > before.share)
    if merit_no_worse(a, b):
        if not worse_floors:
            return _Ruling(True, 2)
        light = any(w.startswith("floors_light:") for w in second.warnings)
        is_now = None if after.gap is None else f"is {after.gap:.4g} mm,"
        if not light and after.share <= _MOST_SHORT:
            return _Ruling(True, 3, f"the {_short_floor(after, is_now)}")
        if is_now is not None and after.share > _MOST_SHORT:
            reason = f"its {_short_floor(after, is_now)}"
        elif light:
            reason = "it held your floors only lightly"
        else:
            reason = "its floors could not be checked"
        return _Ruling(False, 3, reason)
    if before is not None and after is None:
        return _Ruling(
            True,
            4,
            f"after the first pass the image was better (quality {_quality_text(a)}), "
            f"but the {_short_floor(before, 'was')}",
        )
    return _Ruling(
        False,
        5,
        f"the image got worse (quality {_quality_text(a)} -> {_quality_text(b)})",
    )


@dataclass
class _Spent:
    """What the second pass spent outside its runs, and whether all is counted.

    Attributes:
        known: Whether the count of every measuring and run is known.
        evaluations: The evaluations of a measuring whose run did not start.
        seconds: The seconds of such a measuring; also those of a measuring that
            raised, and of the measuring before a run that raised.
        short: Why that run did not start, as a ``stop_reason``, or None.
    """

    known: bool = True
    evaluations: int = 0
    seconds: float = 0.0
    short: str | None = None


@dataclass(frozen=True)
class _Second:
    """What the second pass of a call came to.

    Attributes:
        done: Its pass, judged, or None when no run of it ended.
        evaluations: The evaluations of the call's second part, the measurings
            with them, or None when one count is not known.
        seconds: The seconds of that part, or None when unknown.
        stop_reason: How it ended.
        why: Why it came to nothing, when ``done`` is None.
        given: Whether the caller gave the floors.
    """

    done: _Pass | None
    evaluations: int | None
    seconds: float | None
    stop_reason: str | None
    why: str
    given: bool


def _ruling(first: _Pass, second: _Second) -> _Ruling | None:
    """The ruling on a second pass, or None when it cannot stand at all.

    It can only when today's rules keep it and it accepted a step.
    """
    done = second.done
    if done is None or done.outcome.verdict != "pass" or not done.outcome.iterations:
        return None
    return _second_stands(first, done, second.given)


def _second_object(first: _Pass, second: _Second) -> dict[str, Any]:
    """The ``second_pass`` object of the answer, of a second pass that began.

    Args:
        first: The first pass.
        second: What the second came to.

    Returns:
        What the second pass was by itself.
    """
    done = second.done
    if done is None:
        return _second_entry(
            False, second.why, second.stop_reason, 0, second.evaluations, None, None
        )
    outcome = done.outcome
    ruling = _ruling(first, second)
    if ruling is not None and not ruling.stands:
        why = ruling.reason
    elif ruling is not None or outcome.verdict != "pass":
        why = outcome.why
    elif second.stop_reason == "cancelled":
        why = "stopped"
    else:
        why = "no step was accepted"
    return _second_entry(
        ruling is not None and ruling.stands,
        why,
        second.stop_reason,
        outcome.iterations,
        second.evaluations,
        outcome.quality_before,
        outcome.quality_after,
    )


def _call_notes(first: _OptimizeBuild, chosen: _Pass) -> list[str]:
    """The start notes of a call whose second pass's lens stands.

    Args:
        first: The build of the first pass, whose ``floor_start`` speaks of the
            call's start.
        chosen: The second pass.

    Returns:
        The notes of its build, with that ``floor_start``, and the
        ``floor_left_out`` of the build its lens came from, unless its warnings
        say it.
    """
    drop = ("floor_start:", "floor_left_out:")
    notes = [n for n in chosen.build.start_notes if not n.startswith(drop)]
    notes += [n for n in first.start_notes if n.startswith("floor_start:")]
    if chosen.left_out is not None and chosen.left_out not in chosen.warnings:
        notes.append(chosen.left_out)
    return notes


def _join(first: _Pass, second: _Second | None, stopped: bool = False) -> _Pass:
    """Make one result of the passes of a call, to be answered as one.

    Args:
        first: The first pass.
        second: What the second came to, or None when none began.
        stopped: Without a second pass, whether STOP came just before it; with
            one, ``second.stop_reason`` says whether STOP ended it.

    Returns:
        The pass whose lens stands, the first when neither does, with the counts,
        the end and the words of the whole call.
    """
    ruling = None if second is None else _ruling(first, second)
    done = None if second is None else second.done
    stands = ruling is not None and ruling.stands
    chosen = done if stands else first
    mine, theirs = first.outcome, None if done is None else done.outcome
    changes: dict[str, Any] = {}
    moved, build = chosen.moved, chosen.build
    if stands:
        iterations = theirs.iterations
        if mine.verdict == "pass":  # the second started from the first's lens
            iterations += mine.iterations
            moved = moved or first.moved
        before, after = mine.quality_before, theirs.quality_after
        word = "merit" if first.build.applied is None else "quality"
        floors = ""
        if first.build.start_floors is not None:  # two stages judged the start
            start = _maybe_finite(before), first.build.start_floors[1]
            short = 0.0 if done.worst is None else done.worst.share
            floors = _floor_words(_stands(start, (_maybe_finite(after), short)), short)
        why = f"{floors}{word} {_quality_text(before)} -> {_quality_text(after)}"
        why = f"{why}; the lens verifies"
        if ruling.row == 3:
            why = f"{ruling.reason}; {why}"
        elif ruling.row == 4:
            why = f"{why}; {ruling.reason}"
        changes = {
            "why": why,
            "merit_before": before,
            "merit_after": after,
            "quality_before": before,
            "iterations": iterations,
        }
        build = replace(build, start_notes=_call_notes(first.build, done))
    elif ruling is not None and ruling.row == 3:
        changes["why"] = (
            f"{mine.why}; a second pass reached quality "
            f"{_quality_text(theirs.quality_after)}, but {ruling.reason}, so its "
            "lens was not taken"
        )
    if second is not None:
        stopped = second.stop_reason == "cancelled"
    if stopped:
        changes["stop_reason"] = "cancelled"
        changes["optimizer_message"] = "cancelled by user"
    if second is not None:
        counts = (mine.evaluations, second.evaluations)
        times = [t for t in (mine.run_time_s, second.seconds) if t is not None]
        changes["evaluations"] = None if None in counts else sum(counts)
        changes["run_time_s"] = sum(times) if times else None
        changes["budget_reached"] = (
            mine.budget_reached
            or (theirs is not None and theirs.budget_reached)
            or second.stop_reason == "time_budget"
        )
    if second is not None or stopped:  # the first pass had ended
        changes["stopped_at_start"] = False
    stages = first.stages
    if stages is not None:
        both = [(1, stages), (2, [] if done is None else done.stages or [])]
        stages = [{**entry, "pass": n} for n, part in both for entry in part]
    return replace(
        chosen,
        build=build,
        outcome=replace(chosen.outcome, **changes),
        moved=moved,
        stages=stages,
        lost_steps=not stands and theirs is not None and bool(theirs.iterations),
    )


def _air_crossed_warnings(
    outcome: OptimizeOutcome, applied: dict[str, float] | None
) -> list[str]:
    """Return the ``air_crossed`` text of a run thrown away for an air gap.

    Args:
        outcome: The outcome, whose ``failed_checks`` are read.
        applied: The floors applied, or None without floors.

    Returns:
        One text that says what held the air gaps' edges when a check of an
        air gap failed, else nothing.
    """
    if not any(n.startswith("edge_thickness_air_s") for n in outcome.failed_checks):
        return []
    if "min_edge_air" not in (applied or {}):
        return [
            "air_crossed: floors had no min_edge_air, so no floor held the edges "
            "of the air gaps."
        ]
    return [
        "air_crossed: min_edge_air is a penalty, read at another beam size than "
        "this check, usually that of the start."
    ]


def _stopped_warnings(outcome: OptimizeOutcome, lost_steps: bool = False) -> list[str]:
    """Return the ``run_stopped`` text of a run that STOP ended, else nothing.

    With a step accepted it names the step and not the lens: a run that got
    worse is restored. With none it says that the lens is as it was only when
    the variables stand at their start values.

    Args:
        outcome: The outcome of one optimize run outside a ramp.
        lost_steps: ``_Pass.lost_steps``.

    Returns:
        One warning, or none.
    """
    if outcome.stop_reason != "cancelled":
        return []
    if lost_steps:
        return [
            "run_stopped: the run was stopped in its second pass, and the work of "
            "that pass was discarded. Tell the user."
        ]
    if outcome.iterations:
        return [
            "run_stopped: the run was stopped; the last accepted step is step "
            f"{outcome.iterations}, and any work after it was discarded. Tell the "
            "user."
        ]
    lens = " The lens is as it was." if outcome.stopped_at_start else ""
    return [
        "run_stopped: the run was stopped with no step accepted. Tell the user." + lens
    ]


class _StepObserver:
    """Publish one ``step`` event per throttle window for one optimize attempt.

    Optiland calls :meth:`on_step` on the optimizer thread after every
    accepted step. The counter counts every one of those calls; the events are
    throttled by the link, and the merit and the lens snapshot are read there
    and then, on that thread — the only moment both describe the design the
    run has actually accepted. Nothing here may raise: an
    exception from an observer would end the run it is watching.

    Args:
        link: The link to publish on.
        problem: The problem of this attempt, source of the merit.
        lens: The lens of this attempt, source of the snapshot.
        handle: The handle the step's lens belongs to — always the caller's
            own, never the ramp's private trial key.
        zoom: On a zoom, its table and the lenses of its positions, whose gaps
            every step carries; position 0's lens is ``lens``.
        check: Whether to tell, when the optimizer ends, that the result is
            being checked. Not for a step of a ramp, whose next step runs on.
            The attribute of this name may be replaced by a function of the
            optimizer's result that says whether no run can follow; if it says
            no, the word is owed until :meth:`say_check`.
        offset: The steps sent before this attempt, added to every ``iter``.
        merit: What ``merit`` reads, instead of the problem's own merit.
        firm: ``(rows, weight)``: the operands of ``setup`` that are told with
            that weight.
    """

    def __init__(
        self,
        link: WatchLink,
        problem: OptimizationProblem,
        lens: Optic,
        handle: str,
        zoom: tuple[Zoom, list[Optic]] | None = None,
        check: bool | Callable[[Any], bool] = False,
        offset: int = 0,
        merit: Callable[[], Any] | None = None,
        firm: tuple[list[Any], float] | None = None,
    ) -> None:
        """Remember what to read and where to send it."""
        self._link = link
        self._problem = problem
        self._lens = lens
        self._handle = handle
        self._zoom = None if zoom is None else zoom[0]
        self._views = [] if zoom is None else list(zoom[1])
        self.check = check
        self.owed = False
        self.iterations = 0
        self._offset = offset
        self._merit = (lambda: problem.sum_squared()) if merit is None else merit
        self._firm = firm
        self.started: float | None = None
        # a run may hold another aiming while a step is read; the window gets
        # the lens's own, as it was before the run
        self._aiming: dict[str, Any] | None = None
        with contextlib.suppress(Exception):  # an unreadable lens sends no step
            self._aiming = dict(lens.ray_tracer.ray_aiming_config)

    def on_start(self, state: Any) -> None:
        """Note when the optimizer started; the session opens the run itself.

        A run that reached the optimizer takes back what an earlier one owed.
        """
        self.started = time.monotonic()
        self.owed = False

    def on_step(self, state: Any) -> None:
        """Count this step, and publish it when the throttle says one may go.

        The link is only asked what it already knows. Opening a link is the
        start of a depth-0 tool call's work, never a step's: this runs on the
        optimizer thread, where a dial would spend its connect timeout inside
        the run and have the run answer for it. A viewer that appears while a
        run is going is therefore picked up by the link's own thread, where
        the server runs one, or by the next tool call, never by the next step,
        and a step that arrives while no link is open — or before the
        throttle's quarter second is up — is over here.
        """
        self.iterations += 1
        if not self._link.connected or not self._link.step_due():
            return
        merit = self._read(self._merit)
        try:
            evals = state.n_evals
        except Exception:  # noqa: BLE001 - no state, or a count that cannot be read
            evals = None
        try:
            optic = self._lens.to_dict()
            if self._aiming is not None and "ray_tracer" in optic:
                optic["ray_tracer"]["ray_aiming_config"] = dict(self._aiming)
            # a step without its gaps would take the table off the window
            gaps = None if self._zoom is None else self._gaps()
        except Exception:  # noqa: BLE001 - no snapshot, no step event
            return
        event = {
            "event": "step",
            "handle": self._handle,
            "iter": self._offset + self.iterations,
            "merit": merit,
            "optic": optic,
            "values": self._values(),
            "evals": evals if type(evals) is int else None,
        }
        if gaps is not None:
            event["zoom"] = _zoom_event(self._zoom.names, self._zoom.surfaces, gaps)
        self._link.publish(event)

    def _gaps(self) -> list[list[float]]:
        """The moving gaps of every position as its lens holds them now.

        Raises:
            ValueError: A gap that is not a finite number.
        """
        gaps = [
            [_scalar(view.surfaces[k].thickness) for k in self._zoom.surfaces]
            for view in self._views
        ]
        if not all(math.isfinite(gap) for row in gaps for gap in row):
            msg = "a moving gap is not finite"
            raise ValueError(msg)
        return gaps

    @staticmethod
    def _read(call: Callable[[], Any]) -> float | None:
        """What ``call`` returns as a finite float, or None; it never raises."""
        try:
            value = _scalar(call())
        except Exception:  # noqa: BLE001 - a number this tool cannot read is null
            return None
        return value if math.isfinite(value) else None

    def _values(self) -> list[float | None]:
        """Each variable's physical value, in order; it never raises."""
        try:
            variables = list(self._problem.variables)
        except Exception:  # noqa: BLE001 - variables that cannot be listed
            return []
        return [self._read(lambda v=v: v.variable.get_value()) for v in variables]

    def publish_setup(
        self, rows: list[dict[str, Any]], default_merit: dict[str, Any] | None
    ) -> None:
        """Tell the viewer what this attempt is about to optimize.

        Args:
            rows: The caller's variables, as ``_opt_variables`` returned them,
                in the order the problem holds them.
            default_merit: The default merit's settings, or None without one.

        On a zoom there is one variable per variable of the problem, each with
        the name of the position whose gap it is, or null for one that all
        positions share; no operands are sent. The event is built without a
        linked window too, for one that comes later, but then with a null
        merit.
        """
        variables = []
        for row in rows:
            variable = _variable_entry(row)
            if self._zoom is None:
                variables.append(variable)
                continue
            places = _variable_places(
                row["type"], row["surface"], row["position"], self._zoom
            )
            for place in places:
                name = None if place is None else self._zoom.names[place]
                variables.append({**variable, "position": name})
        # the caller's rows, then the floor rows that survived the dummy filter
        held = self._problem.operands.operands if self._zoom is None else ()
        operands = [_operand_entry(operand) for operand in held]
        if self._firm is not None:
            floor_ids = {id(operand) for operand in self._firm[0]}
            for operand, entry in zip(held, operands, strict=True):
                if id(operand) in floor_ids:
                    entry["weight"] = self._firm[1]
        event = {
            "event": "setup",
            "handle": self._handle,
            "variables": variables,
            "operands": operands,
            "start": self._values(),
            # not worth a trace for nobody: a late curve starts with a step
            "merit": self._read(self._merit) if self._link.connected else None,
            "surfaces": len(self._lens.surfaces),
            "default_merit": default_merit,
        }
        if self._zoom is not None:
            event["zoom"] = True
        self._link.publish(event)

    def on_end(self, state: Any, result: Any) -> None:
        """Say that the result is now being checked, or owe it.

        The check of a result takes time after the optimizer's last step, and a
        person watching has nothing left to stop. The session closes the run.
        """
        with contextlib.suppress(Exception):  # the run must not answer for it
            check = self.check
            if not check:
                return
            self.owed = True
            if not callable(check) or check(result):
                self.say_check()

    def say_check(self) -> None:
        """Say that the result is being checked, if that is still owed."""
        if not self.owed:
            return
        self.owed = False
        with contextlib.suppress(Exception):
            self._link.publish(
                {
                    "event": "run",
                    "state": "check",
                    "tool": "optimize",
                    "stop_reason": None,
                }
            )

    def following(
        self,
        problem: OptimizationProblem,
        lens: Optic,
        merit: Callable[[], Any] | None = None,
    ) -> _StepObserver:
        """The observer of the call's next run; its steps go on from this one's.

        What this one owes goes to it, until its run reaches the optimizer.

        Args:
            problem: The problem of that run.
            lens: Its lens.
            merit: What its ``merit`` reads, or None for the problem's own.
        """
        later = _StepObserver(
            self._link,
            problem,
            lens,
            self._handle,
            check=True,
            offset=self._offset + self.iterations,
            merit=merit,
        )
        later.owed = self.owed
        return later


class DesignSession(LensSession):
    """A ``LensSession`` that can also build and edit lenses.

    Every tool, including the five inherited ones, runs alone under the
    session's one re-entrant lock, on the NumPy backend, with anything it
    prints sent to stderr. Refusals are ``ValueError`` messages of the form
    ``[code] problem. Fix: remedy``.

    Args:
        root: The only directory, including its subdirectories, that lens files
            may be loaded from or saved to.
    """

    def __init__(self, root: str | Path) -> None:
        """Start with no lenses loaded and one lock for every tool call.

        Args:
            root: The only directory, including its subdirectories, that lens
                files may be loaded from or saved to.
        """
        super().__init__(root)
        self._lock = threading.RLock()
        # The watch link: it starts no thread and reads no file until a
        # tool call or, where the server started it, the link's following
        # thread finds a viewer's port file under the root. ``_watch_depth``
        # counts the ``_exclusive`` blocks this thread has entered, so a tool
        # called by another tool is not a second call; ``_watch_owner`` says
        # whether the body running now is that outermost call; ``_watch_ramp``
        # carries the ramp's one token and the caller's real handle down into
        # the optimize call of each of its steps.
        self._watch = WatchLink(self.root, on_link=self._watch_greet)
        self._watch_depth = 0
        self._watch_owner = False
        self._watch_ramp: tuple[CancelToken, str] | None = None
        # True while ramp_aperture runs: its "default" floors are the full
        # shares with the heavy weight, not the capped ones.
        self._full_floors = False
        # The handles that are zoom lenses, each with its table of positions.
        self._zooms: dict[str, Zoom] = {}
        # The handles whose lens has a mounting rim; no lens object carries it.
        self._rims: dict[str, design_verify.Rim] = {}
        # The files that held pickups or solves when load_lens last read them.
        self._linked_files: set[Path] = set()
        # The window open_viewer started last, until a link opens or it ends.
        self._viewer_process: subprocess.Popen | None = None

    @contextlib.contextmanager
    def _exclusive(self) -> Iterator[None]:
        """Enter the session's lock, its stdout guard and the NumPy backend.

        Every public tool method runs its whole body inside this block, so no
        two tool calls — over MCP or called directly — ever touch the session
        at the same time, nothing a tool prints can reach stdout (the protocol
        writes there), and the process-global NumPy switch is never entered by
        two threads at once. The three are entered in this strict order — the
        lock, then the redirect, then NumPy — and left in reverse, so the
        backend and the redirect belong to whichever thread holds the lock.
        The lock is re-entrant: a tool may call another tool while holding it
        (``set_system`` reads its new lens back through ``check_lens``).

        The block also counts the nesting depth of the calling thread, which
        is how :meth:`_watch_invoke` tells a tool the person watching called
        from one a tool called.

        Yields:
            Nothing; the enclosed block runs alone, quietly, on NumPy.
        """
        with self._lock, contextlib.redirect_stdout(sys.stderr), numpy_backend():
            self._watch_depth += 1
            try:
                yield
            finally:
                self._watch_depth -= 1

    # -- the watch link -------------------------------------------------------

    def _watch_invoke(self, name: str, call: Callable[[], Any]) -> Any:
        """Run one tool body and publish what the person watching sees.

        Every tool wrapper calls this with the session lock held. Only the
        outermost call publishes: ``ramp_aperture`` calls ``optimize`` and
        ``set_system`` calls ``check_lens``, and that inner work is not a call
        the viewer asked for, so it opens no run and publishes no ``lens`` or
        ``call`` event. The outermost call is offered the
        link first — the one cheap ``stat`` of a session with no viewer — and
        is answered afterwards with its ``lens`` event, when it left a new
        lens behind, and its ``call`` event.

        A call the client cancelled while it waited for the lock stops here,
        before its body and before anything is published: nobody would hear
        what it did. Only the outermost call looks; once a tool is under way,
        the tools it calls run.

        The outermost call is also the one that is asked about zoom lenses: a
        tool that does not work on one is refused here, and describe_lens has
        the table added to its answer.

        Args:
            name: The tool's name, as the events spell it.
            call: The bound tool body, called with no arguments.

        Returns:
            Whatever the body returned.

        Raises:
            ValueError: ``[cancelled]`` when the call was cancelled before it
                got the lock; ``[unsupported_system]`` for a zoom lens given to
                a tool that does not work on one.
        """
        outermost = self._watch_depth == 1  # the wrapper holds the one lock
        token = CALL_TOKEN.get()
        if outermost and token is not None and token.cancelled:
            raise refuse(Refusal.CANCELLED, "the call was cancelled before it started.")
        saved = self._watch_owner
        self._watch_owner = outermost
        try:
            # open_viewer dials itself, after it has read which window it started
            if outermost and name != "open_viewer":
                # a link a window tool opens is not greeted, so that the kept
                # lens does not replace what the person edited
                if name in _WINDOW_TOOLS:
                    self._watch.poll(greet=False)
                else:
                    self._watch.poll()
            try:
                named = self._named_handle(call) if outermost else None
                zoomed = named if named in self._zooms else None
                if zoomed is not None and name not in _ZOOM_TOOLS:
                    raise refuse(
                        Refusal.UNSUPPORTED_SYSTEM,
                        f"{name} does not work on a zoom lens yet; {zoomed} has "
                        f"{len(self._zooms[zoomed].names)} positions",
                        fix="read it with evaluate, grade, verify_lens, first_order "
                        "or render_layout and a position; or copy_lens, then "
                        "set_zoom with positions null, to work on position 0 as a "
                        "plain lens",
                    )
                result = call()
                if zoomed is not None and name == "describe_lens":
                    result["zoom"] = zoom_table(
                        self._lenses[zoomed], self._zooms[zoomed]
                    )
                if name == "describe_lens":
                    _tell_rim(result, self._rims.get(named))
            except BaseException as exc:
                if outermost:
                    code = _refusal_code(exc)
                    self._publish_quietly(lambda: self._watch_call(name, False, code))
                raise
            if outermost:
                self._publish_quietly(lambda: self._watch_result(name, result))
            return result
        finally:
            self._watch_owner = saved

    def _named_handle(self, call: Callable[[], Any]) -> str | None:
        """Return the text a tool call gives as its ``handle``, if it does.

        Args:
            call: The bound tool body, a ``functools.partial``.

        Returns:
            The handle, or None for a call without a ``handle`` that is a text.
            Arguments that do not fit the tool are left to the call.
        """
        if not isinstance(call, functools.partial):
            return None
        try:
            bound = inspect.signature(call.func).bind_partial(
                *call.args, **call.keywords
            )
        except TypeError:
            return None
        handle = bound.arguments.get("handle")
        return handle if isinstance(handle, str) else None

    def _position(
        self, handle: str, position: int | None
    ) -> tuple[Optic, dict[str, Any] | None]:
        """Return the lens a reading tool looks at, and which position it is.

        Args:
            handle: The handle the tool was given.
            position: The tool's ``position`` argument.

        Returns:
            For a plain lens the lens itself and None; for a zoom the lens of the
            position (null is position 0) and its ``{index, name}``.

        Raises:
            ValueError: ``[unknown_handle]``; ``[bad_input]`` for a position on a
                plain lens or one that is not a whole number;
                ``[out_of_range]`` for a position the zoom does not have.
        """
        lens = self._get(handle)
        zoom = self._zooms.get(handle)
        if zoom is None:
            if position is not None:
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"{handle} is no zoom lens, so it takes no position.",
                    fix="leave position out",
                )
            return lens, None
        index = 0 if position is None else _position_number("position", position, zoom)
        with _zoom_errors():
            view = position_lens(lens, zoom, index)
        return view, {"index": index, "name": zoom.names[index]}

    def _zoom_sizes(
        self, handle: str
    ) -> tuple[
        dict[int, float], list[str], list[str], list[design_verify.Beams | None]
    ]:
        """Return the sizes the elements of a zoom have: an element has only one.

        Args:
            handle: The handle of a zoom lens.

        Returns:
            The largest semi-diameter in mm per surface over all positions, each
            traced on its own lens; the names of the positions that have none (a
            trace failed, or the check was refused); the names of those that
            have only the sizes of the paraxial aiming; and the traced rays of
            each position, in order, to judge it without a second trace.

        Raises:
            ValueError: What ``_position`` raises.
        """
        beams: list[design_verify.Beams | None] = []
        missing: list[str] = []
        narrow: list[str] = []
        for index in range(len(self._zooms[handle].names)):
            lens, where = self._position(handle, index)
            own = design_verify.trace_beams(lens)
            if own is not None and own.aiming_note is not None:
                narrow.append(where["name"])
            if own is None or not own.radii:
                missing.append(where["name"])
            beams.append(own)
        sizes = design_verify.largest_semi_diameters(b.radii for b in beams if b)
        return sizes, missing, narrow, beams

    def _set_floor_heights(self, handle: str, first: Optic, name: str) -> list[str]:
        """Give position 0 the beam heights the edge floors of a zoom are read at.

        An element has one size, so these are the largest semi-diameters over all
        positions; when a position or a surface has none, the paraxial beam
        heights of position 0. They are explicit while the floors are made and
        for the run, except that a lens with a chebyshev, zernike, forbes or
        nurbs surface has paraxial heights once they are made; after the run the
        floors are judged at the traced (or these starting) heights, and the
        kept zoom has derived paraxial heights.

        Args:
            handle: The handle of the zoom.
            first: The copy of position 0 that the run is made on; the
                semi-apertures of surfaces 1 to N-2 are written, in the paraxial
                fallback those of every surface.
            name: The name of position 0.

        Returns:
            The ``floor_heights_stale`` warning when the largest semi-diameters
            are not used, else nothing.

        Raises:
            ValueError: What ``_zoom_sizes`` raises.
        """
        sizes, missing, _, _ = self._zoom_sizes(handle)
        inner = range(1, len(first.surfaces) - 1)
        if not missing and all(k in sizes for k in inner):
            for k in inner:
                first.surfaces[k].set_semi_aperture(sizes[k])
            return []
        why = _refresh_semi_diameters(first)
        _hold_heights(first)
        if why is not None:
            return [f"floor_heights_stale: {why}; edge floors may use old beam heights"]
        return [
            "floor_heights_stale: the beam was not traced at every position; edge "
            f"floors use the paraxial beam heights of {name}"
        ]

    def _zoom_default_floors(self, views: list[Optic], zoom: Zoom) -> dict[str, float]:
        """Return the ``"default"`` floors of a zoom, from its smallest |f2|.

        Args:
            views: The position lenses, position 0 first.
            zoom: The table of the zoom.

        Returns:
            The full floors, as ``_default_floors`` gives them.

        Raises:
            ValueError: ``[optic_refused]`` when a position has no finite,
                non-zero focal length.
        """
        fix = "give the lens power first, or pass floors yourself"
        efls = []
        for name, view in zip(zoom.names, views, strict=True):
            with _fail_as(
                f"the default floors need the lens's focal length at {name}", fix=fix
            ):
                efl = _scalar(view.paraxial.f2())
            if not math.isfinite(efl) or efl == 0:
                raise refuse(
                    Refusal.OPTIC_REFUSED,
                    "the default floors need a finite, non-zero focal length; this "
                    f"lens has f2 = {json_safe(efl)} mm at {name}.",
                    fix=fix,
                )
            efls.append(efl)
        return _default_floors(min(efls, key=abs))

    def _zoom_note(self, handle: str) -> list[str]:
        """Return the warning an edit of a zoom lens carries, or nothing."""
        zoom = self._zooms.get(handle)
        if zoom is None:
            return []
        return [
            "zoom: check and first-order values here are of position 0, "
            f"{zoom.names[0]}; verify_lens judges all positions."
        ]

    def _set_rim(self, handle: str, rim: design_verify.Rim | None) -> None:
        """Give the lens under ``handle`` this mounting rim, or none."""
        if rim is None:
            self._rims.pop(handle, None)
        else:
            self._rims[handle] = rim

    def _judge_at_rim(
        self, handle: str, warns: list[str], floors: dict[str, float] | None
    ) -> bool:
        """Check the lens kept under ``handle`` once more, at its mounting rim.

        It is ``verify_lens`` that is asked, so that this says what it says next.
        The shape warnings of its check take the place of those in ``warns``, and
        a ``rim`` warning stands first when the lens fails or cannot be checked.

        Args:
            handle: The handle whose lens was just kept.
            warns: The warnings of the call, changed in place.
            floors: The floors of the run that was kept, or None without.

        Returns:
            Whether the lens was checked and fails; False without a rim.
        """
        if handle not in self._rims:
            return False
        zoom = self._zooms.get(handle)
        names = () if zoom is None else zoom.names
        try:
            report = self.verify_lens(handle)
            note, fails = _rim_note(report, floors)
        except Exception as exc:  # noqa: BLE001 - the run is kept all the same
            text = str(exc)
            if not _is_refusal_text(text):
                text = f"{type(exc).__name__}: {text}"
            warns.insert(0, _rim_unchecked(text))
            return False
        # a lens that was not judged keeps what the check at the beam said
        if fails or note is None:
            old = [i for i, text in enumerate(warns) if _of_shape(text, names)]
            at = old[0] if old else len(warns)
            warns[:] = [text for text in warns if not _of_shape(text, names)]
            warns[at:at] = [t for t in report["warnings"] if _of_shape(t, names)]
        if note is not None:
            warns.insert(0, note)
        return fails

    def _publish_quietly(self, publish: Callable[[], None]) -> None:
        """Run one publication; a viewer is never the reason a tool fails.

        The tool has already done its work — and, on the failure path, the
        caller is about to see the real exception — so nothing the watch link
        does may add an error of its own: a lens that cannot be written out is
        a missing event, not a refused call.

        Args:
            publish: The publication to attempt.
        """
        with contextlib.suppress(Exception):  # a viewer is never a tool's problem
            publish()

    @staticmethod
    def _watch_changed(name: str, result: dict[str, Any]) -> bool:
        """Whether a successful call of ``name`` left a new lens under a handle.

        A dry run of ``optimize`` builds everything and stores nothing, so it
        publishes no ``lens`` event; every other success of
        one of the sixteen lens-changing tools does. A null handle, which
        starting_points gives when no candidate passes, publishes none either.
        """
        if name not in _WATCH_LENS_TOOLS:
            return False
        return name != "optimize" or "verdict" in result

    def _watch_result(self, name: str, result: Any) -> None:
        """Publish the ``lens`` event, when one is owed, and the ``call`` event."""
        if isinstance(result, dict) and self._watch_changed(name, result):
            handle = result.get("handle")
            if isinstance(handle, str):
                self._watch_lens(handle, name)
        self._watch_call(name, True, None)

    def _watch_call(self, tool: str, ok: bool, code: str | None) -> None:
        """Publish the ``call`` event that closes one tool call."""
        event = {"event": "call", "tool": tool, "ok": ok, "code": code}
        self._watch.publish(event)

    def _watch_lens(
        self,
        handle: str,
        tool: str,
        out: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Hand the lens a tool left to the link, linked or not.

        The link keeps it, so a viewer that opens later is shown the lens of
        the last call that changed one, under the name of that tool.

        Args:
            handle: The lens.
            tool: The tool that left it.
            out: Where the event goes: ``publish`` when None, or ``keep``.
        """
        lens = self._lenses.get(handle)
        if lens is None:
            return
        event = {
            "event": "lens",
            "handle": handle,
            "tool": tool,
            "optic": lens.to_dict(),
        }
        zoom = self._zooms.get(handle)
        if zoom is not None:  # the optic is position 0: the window says so
            gaps = [
                [row["gaps"][str(s)] for s in zoom.surfaces]
                for row in zoom_table(lens, zoom)
            ]
            event["zoom"] = _zoom_event(zoom.names, zoom.surfaces, gaps)
        (out or self._watch.publish)(event)

    def _watch_run_lens(self, handle: str, tool: str) -> None:
        """Say which lens a run is on, before the run is announced.

        Args:
            handle: The lens the run is for.
            tool: The tool that runs.
        """

        def marked(event: dict[str, Any]) -> None:
            self._watch.publish({**event, "for_run": True})

        self._publish_quietly(lambda: self._watch_lens(handle, tool, marked))

    def _watch_greet(self) -> None:
        """Note that a viewer has just opened; the link greets it itself."""
        self._viewer_process = None  # a window is here: none is waited for

    def _watch_run(
        self,
        tool: str,
        state: str,
        stop_reason: str | None,
        merit: float | None = None,
        kept: bool | None = None,
    ) -> None:
        """Publish the ``run`` event that opens or closes one run.

        ``merit`` and ``kept`` go with the end only: the final merit, and whether
        the result stands under the handle, both None when the tool cannot say.
        """
        event = {
            "event": "run",
            "state": state,
            "tool": tool,
            "stop_reason": stop_reason,
        }
        if state == "end":
            event.update(merit=merit, kept=kept)
        self._watch.publish(event)

    def close(self) -> None:
        """Drop the watch link, leaving the lenses alone.

        It tells the link's following thread to end, closes the socket and
        joins the link's two daemon threads with a bounded wait, so neither
        outlives the server that was streaming to the viewer. It waits for a
        tool that is still running rather than pulling the link out from under
        it, and the following thread goes on looking until then. That wait is
        why the server's exit hook is :meth:`_shutdown_watch` and not this.
        Calling it twice, or with no viewer ever having appeared, is allowed
        and costs nothing. The tools still work afterwards and find a window at
        their calls.
        """
        with self._exclusive():
            self._watch.unfollow()
            self._watch.close()

    def _shutdown_watch(self) -> None:
        """Drop the watch link when the server ends, without the session lock.

        :mod:`atexit` runs once the non-daemon threads have been joined, which
        can still be while a daemon worker holds the session lock in the
        middle of a 300 s ``optimize``; asking for that lock here would make
        the interpreter sit out the rest of that budget. The link keeps its own
        lock and bounded joins, so closing it needs nothing of the session's.
        An armed run is cancelled first, so it ends instead of streaming to a
        viewer that has already gone. The link's following thread is told to
        end first and is not waited for.
        """
        self._watch.unfollow()
        self._watch.cancel_run()
        self._watch.disarm()
        self._watch.close()

    def status(self) -> dict[str, Any]:
        """Report who the server is and what it holds. The agent's first call.

        This reads the session and the installed package metadata and
        changes nothing.

        Returns:
            ``server`` (its name and version), ``optiland`` (its version and
            the source commit its own distribution metadata records),
            ``mcp`` (its version), ``compute_backend`` (always "numpy":
            every tool computes on NumPy, whatever backend the caller set),
            ``handles`` (one ``{handle, num_surfaces, name}`` entry per
            live lens, in the order the handles were made; ``name`` is the
            lens's own name or None, and the entry of a zoom lens has
            ``zoom_positions`` too), ``worker`` (always
            ``{"state": "not_started"}`` in this version), ``jobs`` (always
            empty in this version), ``gui_viewer`` (``{"connected": bool}``:
            whether the link to the watch viewer is open right now, i.e. whether
            someone is watching this session and can press STOP) and
            ``persistence`` (``"in_memory_only"``: handles die with the server).
            No path from the machine appears anywhere in it.
        """
        with self._exclusive():
            return {
                "server": {
                    "name": "optivibe-optiland",
                    "version": _distribution_version("optivibe-optiland"),
                },
                "optiland": {
                    "version": _distribution_version("optiland"),
                    "commit": _optiland_commit(),
                },
                "mcp": {"version": _distribution_version("mcp")},
                "compute_backend": "numpy",
                "handles": [
                    {
                        "handle": handle,
                        "num_surfaces": len(lens.surfaces),
                        "name": _lens_name(lens),
                        **(
                            {"zoom_positions": len(self._zooms[handle].names)}
                            if handle in self._zooms
                            else {}
                        ),
                    }
                    for handle, lens in self._lenses.items()
                ],
                "worker": {"state": "not_started"},
                "jobs": [],
                "gui_viewer": {"connected": self._watch.connected},
                "persistence": "in_memory_only",
            }

    def load_lens(
        self, path: str | None = None, sample: str | None = None
    ) -> dict[str, Any]:
        """Load a lens and return the handle used by the other tools.

        Give exactly one of the arguments. A ``.json`` file with the key
        ``configurations`` is a zoom file: it is loaded as a zoom with its
        positions, and only a file that save_lens wrote is taken. A ``.json``
        file the window saved with its table of positions, or a file of
        ``trail/``, loads as a zoom too; a ``zoom_not_taken`` warning says when
        only one position was loaded. A lens that comes with pickups or solves
        keeps its values and not the links: a ``links_fixed`` warning names
        them. A paraxial lens gets real ray aiming, and a ``ray_aiming``
        warning says so. A ``.json`` file saved with a mounting rim gives the
        handle that rim.

        Args:
            path: An Optiland JSON, Zemax (.zmx), CODE V (.seq) or OSLO (.len)
                file inside the server's root directory.
            sample: The name of a sample lens, such as "CookeTriplet"; see
                list_samples.

        Returns:
            ``handle``, ``num_surfaces`` and ``warnings`` (empty when there is
            nothing to say): a ``loose_glass`` warning names a surface whose
            glass name is not exact, and the glass Optiland took for it. For a
            .zmx file, ``warnings`` also holds what Optiland said while reading
            it, such as a glass it replaced with a model glass; the lens is then
            not the lens of the file. The surface numbers there are the file's,
            so find the surface with describe_lens, then set the glass with
            set_surface. A ``glass_range`` warning names a glass used at a
            wavelength outside its data. A ``vignetting_factors`` warning names the
            fields whose factors change the pupil. For a zoom file also
            ``zoom_positions``, their number, and ``warnings`` holds those
            set_zoom gives too.

        Raises:
            ValueError: ``[unsupported_system]`` for a zoom file that save_lens
                did not write, and the refusals of set_zoom for its positions;
                ``[optic_refused]`` when the pickups and solves of a lens cannot
                be taken off; ``[unknown_material]`` when a glass of a .zmx file
                is in none of its catalogs and has no nd and vd of its own: the
                refusal names such glasses and says how to give the catalogs or
                the values.
        """
        with self._exclusive():
            if sample is not None and sample not in samples.__all__:
                raise refuse(
                    Refusal.UNKNOWN_NAME,
                    f"Unknown sample '{sample}'. Available: "
                    f"{', '.join(samples.__all__)}."
                    f"{did_you_mean(sample, samples.__all__)}",
                )
            said: list[str] = []
            not_taken: list[str] = []
            rebuilt = None
            rim = None
            if sample is None and path is not None:
                file = self._resolve(path)
                if file.suffix.lower() == ".json":
                    rim = _file_rim(file)  # refused before a handle is stored
                    data = _zoom_file_data(file)
                    if data is not None:
                        result = self._load_zoom(data)
                        self._linked_files.discard(file)  # a zoom has no links
                        self._set_rim(result["handle"], rim)
                        return result
                    window, not_taken = _window_zoom(file)
                    if window is not None:
                        result = self._load_window_zoom(file, *window)
                        self._set_rim(result["handle"], rim)
                        return result
                    rebuilt = _json_without_links(file)
            if rebuilt is not None:
                lens, texts = rebuilt
                handle = self._store(lens)["handle"]
                result = {"handle": handle, "num_surfaces": len(lens.surfaces)}
            elif sample is None and path is not None and file.suffix.lower() == ".zmx":
                # Process-wide, as in save_lens: the session's lock is enough.
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        result = self._load_with_optiland(path, sample)
                    except ValueError as exc:
                        found = _READER_NO_GLASS.match(str(exc))
                        if found is None:
                            raise
                        names, catalogs = _zmx_glasses(file, found[1])
                        named = (
                            f"The catalogs the file names: {' '.join(catalogs)}."
                            if catalogs
                            else "The file names no catalog."
                        )
                        raise refuse(
                            Refusal.UNKNOWN_MATERIAL,
                            "not in the glass catalogs of this file as Optiland "
                            "has them, and without nd and vd of its own: "
                            f"{', '.join(names)}. {named}",
                            fix=_GLASS_FIX if catalogs else _GLASS_DATA_FIX,
                        ) from exc
                said = list(
                    dict.fromkeys(
                        str(w.message)
                        for w in caught
                        if issubclass(w.category, UserWarning)
                    )
                )
            else:
                result = self._load_with_optiland(path, sample)
            if rebuilt is None:
                texts = self._take_off_links(result["handle"])
            lens = self._lenses[result["handle"]]
            links.name_ideal_lenses(lens)
            links.gaps_from_positions(lens)
            fixed: list[str] = []
            if texts:
                where = "the file"
                kept = (
                    "The file is unchanged; save under another name to keep its links."
                )
                if sample is not None:
                    where, kept = "the sample", "The sample itself keeps its links."
                fixed = [_links_fixed(texts, where, kept)]
            if sample is None:
                if texts:
                    self._linked_files.add(file)
                else:
                    self._linked_files.discard(file)
            result["warnings"] = [
                *_real_aiming(lens),
                *fixed,
                *result.get("warnings", []),
                *said,
                *_loose_glass_warnings(lens),
                *glass_range_warnings(lens),
                *vignetting_warnings(lens),
                *not_taken,
            ]
            self._set_rim(result["handle"], rim)
            return result

    def _load_with_optiland(
        self, path: str | None, sample: str | None
    ) -> dict[str, Any]:
        """Load a lens with Optiland's load_lens and give it a handle of ours.

        Optiland may number and limit its lenses in its own way, so it loads
        into an empty table. The caller holds the session's lock.

        Args:
            path: As given to load_lens.
            sample: As given to load_lens.

        Returns:
            Optiland's answer, with our handle.
        """
        lenses, self._lenses = self._lenses, {}
        try:
            result = super().load_lens(path=path, sample=sample)
            lens = self._lenses[result["handle"]]
        finally:
            self._lenses = lenses
        result["handle"] = self._store(lens)["handle"]
        return result

    def _take_off_links(self, handle: str) -> list[str]:
        """Replace a lens just loaded by one without its links, if it has any.

        Args:
            handle: The handle the lens was just stored under.

        Returns:
            One text per link; empty for a lens without links.

        Raises:
            ValueError: ``[optic_refused]`` when the lens cannot be rebuilt; the
                handle is then taken back.
        """
        lens = self._lenses[handle]
        if not (len(lens.pickups) or len(lens.solves)):
            return []
        try:
            self._lenses[handle], texts = links.lens_without_links(lens.to_dict())
        except Exception as exc:
            del self._lenses[handle]
            detail = (str(exc) or type(exc).__name__)[:300]
            raise refuse(
                Refusal.OPTIC_REFUSED,
                f"the links of this lens could not be taken off: {detail}",
                fix="remove the pickups and solves where the lens was made, save "
                "it and load it again",
            ) from exc
        return texts

    def _load_zoom(self, data: Any) -> dict[str, Any]:
        """Store the zoom a zoom file holds, or refuse it and store nothing."""
        try:
            lens, positions = read_zoom(data)
            lens, zoom, _, warns = _make_zoom(lens, positions)
            check_zoom(data, lens, zoom)
        except ZoomFileError as exc:
            raise refuse(
                Refusal.UNSUPPORTED_SYSTEM,
                str(exc),
                fix="load a zoom file written by save_lens, or load one lens and "
                "use set_zoom",
            ) from exc
        return self._keep_zoom(lens, zoom, warns)

    def _load_window_zoom(
        self, file: Path, lens: Optic, zoom: Zoom, warns: list[str], texts: list[str]
    ) -> dict[str, Any]:
        """Store the zoom of a file the window saved, as :func:`_table_zoom` gave it.

        Args:
            file: The file it came from, kept in mind when it held links.
            lens: The lens of the first position, without links.
            zoom: The table of the other positions.
            warns: The warnings of set_zoom.
            texts: One text per link taken off.

        Returns:
            The answer of load_lens.
        """
        fixed = []
        if texts:
            fixed = [
                _links_fixed(
                    texts,
                    "the first position of the file",
                    "The file is unchanged; save under another name to keep its "
                    "links. The other positions here differ from the first in the "
                    "gaps of the table only.",
                )
            ]
        result = self._keep_zoom(lens, zoom, warns, fixed)
        if texts:
            self._linked_files.add(file)
        else:
            self._linked_files.discard(file)
        return result

    def _keep_zoom(
        self, lens: Optic, zoom: Zoom, warns: list[str], fixed: Sequence[str] = ()
    ) -> dict[str, Any]:
        """Store a loaded zoom and return the answer of load_lens.

        Args:
            lens: The lens of position 0.
            zoom: The table of the other positions.
            warns: The warnings of set_zoom.
            fixed: The ``links_fixed`` warning, if there is one.
        """
        links.gaps_from_positions(lens)
        warnings_of_load = [
            *_real_aiming(lens),
            *fixed,
            *warns,
            *_loose_glass_warnings(lens),
            *glass_range_warnings(lens),
            *vignetting_warnings(lens),
        ]
        # stored last: a warning that fails leaves no lens behind
        handle = self._store(lens)["handle"]
        self._zooms[handle] = zoom
        return {
            "handle": handle,
            "num_surfaces": len(lens.surfaces),
            "zoom_positions": len(zoom.names),
            "warnings": warnings_of_load,
        }

    def new_lens(self) -> dict[str, Any]:
        """Create an empty lens and return its handle.

        The lens has an object surface at infinity and an image surface, and no
        stop yet. Set its aperture, fields and wavelengths with set_system.
        """
        with self._exclusive():
            lens = Optic()
            lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
            lens.surfaces.add(index=1)
            lens.ray_tracer.set_aiming("robust")
            return self._store(lens)

    def copy_lens(self, handle: str) -> dict[str, Any]:
        """Return a new handle holding an independent copy of a lens.

        Use it for variants and as a manual undo. A zoom lens is copied with its
        positions, a lens with a mounting rim with its rim.

        Args:
            handle: A handle returned by load_lens or new_lens.
        """
        with self._exclusive():
            result = self._store(copy.deepcopy(self._get(handle)))
            if handle in self._zooms:
                self._zooms[result["handle"]] = self._zooms[handle]
            self._set_rim(result["handle"], self._rims.get(handle))
            return result

    def set_zoom(
        self, handle: str, positions: list[dict[str, Any]] | None
    ) -> dict[str, Any]:
        """Make a lens a zoom: 2 to 8 positions that differ in some air gaps.

        The lens under the handle is position 0, the first of ``positions``, and
        its gaps are written into it. Calling again replaces the table; a gap no
        longer in it keeps position 0's value. describe_lens shows the table.
        first_order, evaluate, grade, verify_lens and render_layout take a
        position; ``warnings`` also says when the stop's size differs between the
        positions. For one image size at every position use field_type
        "paraxial_image_height"; each position then has its own angles. The
        object distance is the same at every position.
        set_surface, set_asphere, set_system, insert_surface, remove_surface
        and scale_lens change every position, and optimize, tolerance_sensitivity,
        tolerance_monte_carlo and tolerance_inverse work on all of them
        at once; save_lens writes all of them to a .json file, which load_lens
        reads back; copy_lens copies the lens and its table; the other tools
        refuse a zoom. All or nothing: a refused call leaves the lens and its
        table as they were.

        Args:
            handle: A handle returned by load_lens or new_lens.
            positions: 2 to 8 positions, each ``{"name": ..., "gaps": {...}}``.
                A name is a text of 1 to 32 characters, unlike the others.
                ``gaps`` maps a surface number as text, such as "2", to the gap
                in mm after it, 0 or more; 1 to 8 air gaps, the same in every
                position, each with more than one value among them. null ends
                the zoom and keeps the lens as it is at position 0.

        Returns:
            ``handle``; ``positions``, each with ``index``, ``name``, ``gaps``,
            ``efl_mm``, ``fno``, ``epd_mm`` and ``total_track_mm`` (null for a
            number that is not finite), empty after null; and ``warnings``: a
            ``track_moves`` entry for a position whose total track differs from
            position 0's, and a ``stop_size`` entry when the stop's semi-diameter
            differs by more than 1 % between the positions.

        Raises:
            ValueError: ``[unknown_handle]``; ``[no_effect]`` for null on a lens
                that is no zoom; ``[no_stop]`` or ``[unsupported_system]`` for a
                lens without stop, aperture, fields, wavelengths or primary, a
                folded one or one with mirrors; ``[bad_input]`` for positions of
                the wrong shape, a gap filled with glass or a gap that does not
                move; ``[out_of_range]`` for a count, a surface or a negative
                gap; ``[optic_refused]`` when a gap does not hold its value, as
                with a pickup or a solve on it.
        """
        with self._exclusive():
            original = self._get(handle)
            if positions is None:
                if self._zooms.pop(handle, None) is None:
                    raise refuse(Refusal.NO_EFFECT, f"{handle} is no zoom lens.")
                return {"handle": handle, "positions": [], "warnings": []}
            lens, zoom, rows, warns = _make_zoom(original, positions)
            self._lenses[handle] = lens
            self._zooms[handle] = zoom
            return {"handle": handle, "positions": rows, "warnings": warns}

    def first_order(self, handle: str, position: int | None = None) -> dict[str, Any]:
        # The text up to the position entry is Optiland's, from
        # LensSession.first_order in optiland/mcp/tools.py.
        """Return the first-order (paraxial) properties of a lens.

        Lengths are in mm. EPL is the entrance pupil location from the first
        surface; XPL (exit pupil) and F2 (back focal point) are relative to
        the image surface.

        Args:
            handle: A handle returned by load_lens.
            position: On a zoom lens, the position to read; null is position 0.
        """
        with self._exclusive():
            lens, where = self._position(handle, position)
            with self._trial(handle):
                self._lenses[handle] = lens
                result = LensSession.first_order(self, handle)
            if where is not None:
                result["position"] = where
            return result

    def list_samples(self) -> dict[str, Any]:
        """List the sample lenses that load_lens accepts.

        Each row gives the EFL (mm), F/# and maximum field, or null with a
        reason in ``notes`` when the value is not finite or not available.
        """
        with self._exclusive():
            return {"samples": [_sample_row(name) for name in samples.__all__]}

    def set_system(
        self,
        handle: str,
        aperture_type: str | None = None,
        aperture_value: float | None = None,
        field_type: str | None = None,
        fields: list[float] | None = None,
        wavelengths: list[float] | None = None,
        primary_index: int | None = None,
        field_weights: list[float] | None = None,
        wavelength_weights: list[float] | None = None,
        vignetting: list[list[float]] | None = None,
        ray_aiming: str | None = None,
        rim: dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Replace the aperture, fields and wavelengths of a lens; give it a rim.

        Everything given replaces what was there. On any error the lens is left
        unchanged. A call that changes nothing is refused with [no_effect]. A
        lens whose stop sits on surface 1 is reported in ``warnings``, naming
        the design rule. Fields are y values only: x values the lens had are
        dropped, and ``warnings`` says so. A telecentric object space ends with
        another aperture than objectNA or fields by angle; ``warnings`` says so.

        To change only the ray aiming, give handle and ray_aiming alone;
        everything else then stays as it is. The same with rim alone.

        The mounting rim says how large the elements are: verify_lens, evaluate
        and grade read edges there. Without one they read them at the beam. The
        edge floors of optimize and ramp_aperture hold edges at the beam, not at
        the rim.

        Args:
            handle: A handle returned by load_lens or new_lens.
            aperture_type: "EPD" (mm), "imageFNO", "objectNA",
                "float_by_stop_size" or "paraxialImageFNO" (the legacy name
                Optiland takes for "imageFNO"). This and the next five: give
                all six, or none.
            aperture_value: The aperture value, greater than 0.
            field_type: "angle" (deg), "object_height", "paraxial_image_height"
                or "real_image_height".
            fields: Y field values, 1 to 12 entries.
            wavelengths: Wavelengths in um, 1 to 7 entries.
            primary_index: Index in ``wavelengths`` of the primary wavelength.
            field_weights: One weight per field, greater than 0. Default all 1.
                Only with the six.
            wavelength_weights: One weight per wavelength, greater than 0.
                Default all 1. Only with the six.
            vignetting: Optional [vx, vy] per field, each from 0 up to but not
                including 1. Only with the six.
            ray_aiming: Optional "robust" (real, the default for new and loaded
                lenses), "iterative" or "paraxial". With the six: omit to leave
                it as it is.
            rim: Optional {"margin_mm": number of 0 or more, "ratio": number above
                0 and at most 1}, one or both: an element is as large as the
                larger of beam + margin_mm and beam / ratio, ratio being the clear
                part of the diameter (0.9 for a rim of a tenth). "none" takes it
                off; omit to leave it. With the six, with ray_aiming, with both or
                alone. It stays with the handle and goes into its .json files. Not
                for a lens with a mirror.

        Returns:
            ``readback`` (the settings re-read from the lens, and ``rim`` when the
            lens has one), the system
            check, any warnings (a ``glass_range`` warning names a glass used at
            a wavelength outside its data), and the first-order properties, or
            null with the reason when the lens has no stop or no optical surface
            yet, or no aperture, fields or wavelengths.
        """
        with self._exclusive():
            original = self._get(handle)
            system = {
                "aperture_type": aperture_type,
                "aperture_value": aperture_value,
                "field_type": field_type,
                "fields": fields,
                "wavelengths": wavelengths,
                "primary_index": primary_index,
            }
            weights = {
                "field_weights": field_weights,
                "wavelength_weights": wavelength_weights,
                "vignetting": vignetting,
            }
            missing = [name for name, value in system.items() if value is None]
            no_effect = "These settings are already on the lens."
            fix = None
            held = self._rims.get(handle)
            new_rim = _new_rim(rim, held, "rim")
            if rim is not None and new_rim is not None:
                _refuse_rim_on_mirrors(original)
            # Work on a copy so that a failure part-way leaves the lens as it was.
            if not missing:
                values = self._system_values(**system, **weights, ray_aiming=ray_aiming)
                lens = copy.deepcopy(original)
                self._apply_system(lens, values)
                ended = _end_telecentric(lens)
                readback = _readback(lens)
                if readback == _readback(original) and not ended and new_rim == held:
                    raise refuse(Refusal.NO_EFFECT, no_effect)
                warns = [*ended, *_x_field_warnings(original)]
                _update_paraxial(lens, warns)
            else:
                extras = [name for name, value in weights.items() if value is not None]
                only_rim = rim is not None and ray_aiming is None
                if not (only_rim and len(missing) == len(system) and not extras):
                    _require_aiming_alone(missing, extras, ray_aiming)
                    _check_ray_aiming(ray_aiming)
                mode = original.ray_tracer.ray_aiming_config["mode"]
                if ray_aiming in (None, mode) and new_rim == held:
                    raise refuse(Refusal.NO_EFFECT, no_effect)
                # The aiming, the rim or both, nothing else: no paraxial update.
                fix = (
                    "the lens is unchanged; check it with verify_lens"
                    if ray_aiming is None
                    else "the lens is unchanged; try another ray aiming"
                )
                with _fail_as("the system was not accepted", fix=fix):
                    lens = copy.deepcopy(original)
                    if ray_aiming is not None:
                        lens.ray_tracer.set_aiming(ray_aiming)
                readback = _readback(lens)
                warns = []
            # Check the new lens and take its first order while the handle still
            # shows the old one: both run on whatever lens the handle holds, and
            # a failure in either puts the old one back before anything escapes
            # (the pattern _finish_edit uses).
            what = f"the edit of '{handle}' was refused"
            with self._trial(handle), _fail_as(what, fix=fix):
                self._lenses[handle] = lens
                check = self.check_lens(handle)
                first_order = None
                if (
                    lens.aperture is None
                    or not len(lens.fields)
                    or not len(lens.wavelengths)
                ):
                    first_order_reason = (
                        "first order needs an aperture, fields and wavelengths"
                    )
                elif _has_stop(lens) and len(lens.surfaces) >= 3:
                    first_order = self.first_order(handle)
                    first_order_reason = None
                else:
                    first_order_reason = (
                        "first order needs a stop and at least one optical "
                        "surface between the object and image surfaces"
                    )
            notes = [
                *warns,
                *_stop_warnings(lens),
                *self._zoom_note(handle),
                *glass_range_warnings(lens),
            ]
            _tell_rim(readback, new_rim)
            # last: nothing that can raise runs after the lens is stored
            self._lenses[handle] = lens
            self._set_rim(handle, new_rim)
            return {
                "handle": handle,
                "readback": readback,
                "check": check,
                "warnings": notes,
                "first_order": first_order,
                "first_order_reason": first_order_reason,
            }

    def save_lens(
        self, handle: str, path: str, overwrite: bool = False
    ) -> dict[str, Any]:
        """Save a lens as an Optiland JSON, Zemax, CODE V or OSLO file in the root.

        The file suffix picks Optiland's own writer: ``.json`` (Optiland JSON),
        ``.zmx`` (Zemax), ``.seq`` (CODE V) or ``.len`` (OSLO). A format can
        drop information, so load an exported file back with load_lens and
        compare it with the lens before relying on it. The result carries the
        ``format`` written and any ``warnings`` the writer raised. A .zmx file
        does not carry ray aiming: for a lens traced with anything but
        "paraxial", a warning says so. Saving over a file that held pickups or
        solves when load_lens read it gives a ``links_lost`` warning first. A
        ``.json`` file holds the lens's mounting rim; the other formats cannot,
        and a ``rim_not_saved`` warning says so.

        A zoom lens is saved as ``.json`` only: the file holds every position,
        load_lens reads it back as a zoom, and the file is read back before it
        replaces anything. The result then carries ``zoom_positions`` and a
        ``zoom_file`` warning; Optiland's window cannot open such a file.

        Args:
            handle: A handle returned by load_lens or new_lens.
            path: A ``.json``, ``.zmx``, ``.seq`` or ``.len`` file path, inside
                the server's root directory, whose folder already exists.
            overwrite: Replace the file if it exists. Default False.
        """
        with self._exclusive():
            lens = self._get(handle)
            zoom = self._zooms.get(handle)
            allowed = _SAVE_SUFFIXES
            if zoom is not None:
                allowed = (".json",)
                if isinstance(path, str) and "\x00" not in path:
                    # the suffix of the path _resolve_write works with
                    named = Path(os.path.abspath(self.root / path)).suffix.lower()
                    if named in _ONE_LENS_SUFFIXES:
                        raise refuse(
                            Refusal.UNSUPPORTED_SYSTEM,
                            f"a {named} file would hold position 0 only",
                            fix="save as .json; or copy_lens, set_zoom with "
                            "positions null, and save that",
                        )
            target = self._resolve_write(path, overwrite, suffix=allowed)
            suffix = target.suffix.lower()
            fmt, writer_name = _SAVE_FORMATS[suffix]
            existed = target.exists()
            resolved = target.resolve()
            aiming = lens.ray_tracer.ray_aiming_config["mode"]
            # mkstemp and os.close are inside the try: a folder that will not
            # take a file fails here, as a refusal, and not as a raw OSError
            # whose text the MCP layer hides. temp stays None until the name
            # exists, so the cleanup below has nothing to remove when it does not.
            temp: str | None = None
            texts: list[str] = []
            # built before the temporary file, so their refusals keep their codes
            rim = self._rims.get(handle)
            document = None if zoom is None else _zoom_document(lens, zoom, rim)
            try:
                fd, temp = tempfile.mkstemp(dir=target.parent, suffix=f".tmp{suffix}")
                os.close(fd)
                # The writers are looked up now, so a test can replace them.
                writer = (
                    save_optiland_file
                    if writer_name is None
                    else getattr(fileio, writer_name)
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    if document is None:
                        written = _written(lens, rim) if suffix == ".json" else lens
                        returned = writer(written, temp)
                    else:
                        returned = save_obj_to_json(document, temp)
                if isinstance(returned, list | tuple):
                    texts.extend(str(item) for item in returned)
                texts.extend(str(w.message) for w in caught)
                if zoom is not None:
                    _check_written_zoom(temp, lens, zoom)
                if fmt == "zemax":
                    _check_written_zemax(temp, lens)
                os.replace(temp, target)
                temp = None
            except _ZmxPlacesError as exc:
                raise refuse(Refusal.WRITE_FAILED, str(exc), fix=exc.fix) from exc
            except OSError as exc:
                raise refuse(
                    Refusal.WRITE_FAILED, f"Could not write '{path}': {exc}"
                ) from exc
            except ZoomFileError as exc:
                raise refuse(
                    Refusal.WRITE_FAILED,
                    f"the written file does not read back as this zoom: {exc}"[:600],
                    fix="tell the user the reason; to keep position 0 alone: "
                    "copy_lens, set_zoom with positions null, and save that",
                ) from exc
            except Exception as exc:
                detail = (str(exc) or type(exc).__name__)[:300]
                fix = "fix what the message names"
                if fmt != "optiland-json":
                    fix += ", or save as .json"
                raise refuse(
                    Refusal.WRITE_FAILED,
                    f"Optiland's {fmt} writer could not write this lens: {detail}",
                    fix=fix,
                ) from exc
            finally:
                if temp is not None:
                    with contextlib.suppress(OSError):
                        os.remove(temp)
            lost_links = existed and resolved in self._linked_files
            self._linked_files.discard(resolved)
            unique = list(dict.fromkeys(text[:200] for text in texts))
            if len(unique) > 20:
                unique = [*unique[:20], f"... {len(unique) - 20} more"]
            if rim is not None and suffix != ".json":
                unique = [
                    f"rim_not_saved: a {suffix} file cannot hold the mounting rim of "
                    "this lens. Keep a .json, or give the rim again with set_system "
                    "after loading. Tell the user.",
                    *unique,
                ]
            if suffix == ".zmx" and aiming != "paraxial":
                # In front of the finished list: neither cut nor counted.
                lost = (
                    "ray_aiming: the zemax file does not carry this lens's ray "
                    f'aiming ("{aiming}").'
                )
                unique = [lost, *unique]
            result = {
                "path": target.relative_to(self.root).as_posix(),
                "overwritten": existed,
                "readback": {"bytes": target.stat().st_size},
                "format": fmt,
                "warnings": unique,
            }
            if zoom is not None:
                count = len(zoom.names)
                result["zoom_positions"] = count
                result["warnings"] = [
                    *unique,
                    f"zoom_file: this file holds {count} positions. load_lens reads "
                    "it back as a zoom, and so does Optiland's MultiConfiguration; "
                    "Optiland's window and load_optiland_file cannot open it. Tell "
                    "the user.",
                ]
            if lost_links:
                # In front of all others: neither cut nor counted.
                result["warnings"] = [
                    f"links_lost: {result['path']} held pickups or solves when it "
                    "was loaded; now it holds fixed values only. Tell the user.",
                    *result["warnings"],
                ]
            return result

    def insert_surface(
        self,
        handle: str,
        index: int,
        radius: float | str,
        thickness: float | str,
        material: str | list[str],
        conic: float = 0.0,
        is_stop: bool = False,
    ) -> dict[str, Any]:
        """Insert an optical surface between the object and the image surface.

        On a zoom lens every position gets the surface, with the same gap after
        it; a moving surface at ``index`` or after it moves up in the table with
        the lens.

        Args:
            handle: A handle returned by load_lens or new_lens.
            index: Where to insert, strictly between the object surface (0) and
                the image surface (the last index). The new surface takes this
                index and the ones after it move up.
            radius: The radius of curvature in mm, or "Infinity"/"-Infinity".
            thickness: The gap to the next surface in mm; must be finite.
            material: "air", a glass name such as "N-BK7", or [name, catalog],
                matched strictly, or [name, author] for a material with several
                data sets, such as ["Ge", "Burnett"]. It is the medium after the
                new surface.
            conic: The conic constant. Default 0.
            is_stop: Make the new surface the aperture stop, moving it there.
                Default False.

        Returns:
            ``changed`` (the new row, re-read from the lens), ``readback``
            (every surface, with ``has_stop`` and ``stop_index``), the system
            check and any ``warnings``: a ``glass_range`` warning names a glass
            used at a wavelength outside its data.
        """
        with self._exclusive():
            original = self._get(handle)
            count = len(original.surfaces)
            position = _index("index", index)
            if not 1 <= position <= count - 1:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"index must be between 1 and {count - 1}, the surfaces between "
                    f"the object surface at 0 and the image surface at {count - 1}, "
                    f"got {position}.",
                )
            if not isinstance(is_stop, bool):
                raise refuse(Refusal.BAD_INPUT, "is_stop must be true or false.")
            new_radius = _length("radius", radius, allow_infinite=True)
            new_thickness = _length("thickness", thickness)
            new_conic = _number("conic", conic)
            _check_curvature(new_radius, new_conic, "the new surface")
            band = _band(original.wavelengths.get_wavelengths())
            new_material = _material_value(material, band=band)
            lens = copy.deepcopy(original)
            with _fail_as(f"could not insert a surface at index {position}"):
                lens.surfaces.add(
                    index=position,
                    surface_type="standard",
                    radius=new_radius,
                    thickness=new_thickness,
                    conic=new_conic,
                    material=new_material,
                    is_stop=is_stop,
                )
                if is_stop:
                    lens.surfaces.stop_index = position
                changed = _row(lens, position)
            zoom = self._zooms.get(handle)
            if zoom is not None:
                zoom = _renumbered(zoom, lambda s: s + (s >= position))
            # made before the store: nothing after it may raise
            glass = glass_range_warnings(lens)
            result = self._finish_edit(
                handle, lens, changed, unchanged=False, zoom=zoom
            )
            result["warnings"] += glass
            return result

    def remove_surface(self, handle: str, index: int) -> dict[str, Any]:
        """Remove an optical surface.

        The object surface, the image surface and the stop cannot be removed.
        Removing a surface before the stop shifts the stop down with it, and a
        stop that lands on surface 1 is a warning, not a refusal. On a zoom lens
        every position loses the surface and the moving surfaces after it move
        down; a surface whose gap moves is refused.

        Args:
            handle: A handle returned by load_lens or new_lens.
            index: The surface to remove, strictly between the object surface
                (0) and the image surface (the last index).

        Returns:
            ``changed`` (the removed row, as it was), ``readback``, the system
            check and any ``warnings``.
        """
        with self._exclusive():
            original = self._get(handle)
            count = len(original.surfaces)
            position = _index("index", index)
            if position < 0 or position >= count:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"index must be between 0 and {count - 1}, got {position}.",
                )
            if position == 0:
                raise refuse(
                    Refusal.BAD_INPUT, "the object surface (index 0) cannot be removed."
                )
            if position == count - 1:
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"the image surface (index {count - 1}) cannot be removed.",
                )
            if _stop_index(original) == position:
                raise refuse(
                    Refusal.STOP_REMOVE,
                    f"surface {position} is the stop and cannot be removed.",
                    fix="move the stop first with set_surface(index, is_stop=True) "
                    "on another surface",
                )
            zoom = self._zooms.get(handle)
            if zoom is not None:
                if position in zoom.surfaces:
                    raise refuse(
                        Refusal.BAD_INPUT,
                        f"the gap after surface {position} moves in this zoom, so "
                        "the surface cannot be removed.",
                        fix="end the zoom with set_zoom and positions null, remove "
                        "the surface, then set the positions again",
                    )
                zoom = _renumbered(zoom, lambda s: s - (s > position))
            changed = _row(original, position)
            lens = copy.deepcopy(original)
            with _fail_as(f"could not remove surface {position}"):
                lens.surfaces.remove(index=position)
            return self._finish_edit(handle, lens, changed, unchanged=False, zoom=zoom)

    def set_surface(
        self,
        handle: str,
        index: int,
        radius: float | str | None = None,
        thickness: float | str | None = None,
        material: str | list[str] | None = None,
        conic: float | None = None,
        is_stop: bool | None = None,
    ) -> dict[str, Any]:
        """Change the radius, thickness, material, conic or stop of a surface.

        Give at least one of them. A finite radius on a planar surface
        upgrades it to a standard sphere; the infinite radius a planar
        surface already has changes nothing and is refused ``[no_effect]``
        without changing the surface's geometry class. The object surface
        takes only its thickness and the image surface takes nothing (move
        it with image_solve instead). A call that asks for what the surface
        already has is refused ``[no_effect]``.

        Args:
            handle: A handle returned by load_lens or new_lens.
            index: The surface to change, between the object surface (0) and the
                image surface (the last index).
            radius: The new radius in mm, or "Infinity"/"-Infinity" to
                flatten (a surface that is already flat refuses this).
            thickness: The new gap to the next surface in mm; finite, except on
                the object surface, which is the object distance: "Infinity"
                for an object far away, never "-Infinity".
            material: "air", a glass name such as "N-BK7", or [name, catalog],
                matched strictly, or [name, author] for a material with several
                data sets, such as ["Ge", "Burnett"]. It is the medium after the
                surface.
            conic: The new conic constant; the surface must have a finite radius.
            is_stop: True moves the stop here, so the lens has exactly one stop.
                False is refused when this surface is the stop: move it instead.

        Returns:
            ``changed`` (the row, re-read from the lens), ``readback``, the
            system check and any ``warnings``: a ``glass_range`` warning names a
            glass used at a wavelength outside its data.
        """
        with self._exclusive():
            original = self._get(handle)
            count = len(original.surfaces)
            position = _index("index", index)
            if position < 0 or position >= count:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"index must be between 0 and {count - 1}, got {position}.",
                )
            requested = {
                "radius": radius,
                "thickness": thickness,
                "material": material,
                "conic": conic,
                "is_stop": is_stop,
            }
            given = [name for name, value in requested.items() if value is not None]
            if not given:
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"surface {position}: no value was given to change.",
                    fix="give at least one of radius, thickness, material, conic, "
                    "is_stop",
                )
            if position == count - 1:
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"the image surface (index {count - 1}) takes no edits.",
                    fix="move it to paraxial focus with image_solve",
                )
            if position == 0 and given != ["thickness"]:
                raise refuse(
                    Refusal.BAD_INPUT,
                    "the object surface (index 0) takes only its thickness (the "
                    "object distance).",
                    fix="pass only thickness for surface 0, or edit another surface",
                )
            if is_stop is not None and not isinstance(is_stop, bool):
                raise refuse(Refusal.BAD_INPUT, "is_stop must be true or false.")
            zoom = self._zooms.get(handle)
            moving = () if zoom is None else zoom.surfaces
            if thickness is not None and position in moving:
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"the gap after surface {position} moves in this zoom.",
                    fix="set_zoom sets the moving gaps",
                )
            new_radius = None
            if radius is not None:
                new_radius = _length("radius", radius, allow_infinite=True)
            new_thickness = None
            if thickness is not None:
                at_object = position == 0
                new_thickness = _length(
                    "thickness", thickness, allow_infinite=at_object
                )
                if at_object:
                    _refuse_behind(new_thickness)
            new_conic = None if conic is None else _number("conic", conic)
            band = _band(original.wavelengths.get_wavelengths())
            new_material = (
                None if material is None else _material_value(material, band=band)
            )
            if new_conic is not None:
                base = new_radius
                if base is None:
                    geometry = original.surfaces[position].geometry
                    base = _number_or_none(getattr(geometry, "radius", None))
                _check_curvature(base, new_conic, f"surface {position}")
            if is_stop is False and _stop_index(original) == position:
                raise refuse(
                    Refusal.STOP_UNSET,
                    f"surface {position} is the stop; it cannot be unset.",
                    fix="move the stop with set_surface(index, is_stop=True) on "
                    "another surface, then edit this one",
                )
            stop_before = _stop_index(original)
            lens = copy.deepcopy(original)
            with _fail_as(f"could not change surface {position}"):
                before = _signature(original, position)
                if new_radius is not None:
                    flat = not math.isfinite(new_radius)
                    current = _number_or_none(
                        getattr(original.surfaces[position].geometry, "radius", None)
                    )
                    # A Plane and a flat StandardGeometry both hold an infinite
                    # radius; Optiland's set_radius would replace a Plane with a
                    # StandardGeometry and turn a no-effect write into a class
                    # change, so ask for the flat radius only when the surface is
                    # not already flat.
                    if not (
                        flat and current is not None and not math.isfinite(current)
                    ):
                        lens.updater.set_radius(new_radius, position)
                    if flat and hasattr(lens.surfaces[position].geometry, "k"):
                        # A conic has no effect on a flat surface, so drop it rather
                        # than read back a number that does nothing.
                        lens.updater.set_conic(0.0, position)
                if new_conic is not None:
                    lens.updater.set_conic(new_conic, position)
                if new_thickness is not None:
                    lens.updater.set_thickness(new_thickness, position)
                if new_material is not None:
                    lens.updater.set_material(new_material, position)
                if is_stop is True:
                    lens.surfaces.stop_index = position
                if new_material is not None:
                    for surface in moving:
                        if not _is_air_gap(lens, surface):
                            raise refuse(
                                Refusal.BAD_INPUT,
                                f"the gap after surface {surface} moves in this "
                                "zoom and must stay air.",
                                fix="end the zoom with set_zoom and positions null, "
                                "or set the glass on another surface",
                            )
                changed = _row(lens, position)
                unchanged = (
                    _signature(lens, position) == before
                    and _stop_index(lens) == stop_before
                )
            glass = glass_range_warnings(lens)
            result = self._finish_edit(handle, lens, changed, unchanged=unchanged)
            result["warnings"] += glass
            return result

    def set_asphere(
        self, handle: str, index: int, coefficients: list[float]
    ) -> dict[str, Any]:
        """Make a surface an even asphere, or plain again with an empty list.

        The sag is the conic of the surface's radius and conic, which are kept,
        plus the terms: ``coefficients`` are the r^4, r^6, ... r^18 terms in mm
        units. They are stored as given, trailing zeros included; zeros are
        allowed and make terms an optimize ``asphere_coeff`` variable can
        move: coeff 1 is r^4 (the first entry of ``asphere``), coeff 2 is r^6.
        An empty list removes the terms: a surface with a finite radius becomes
        a standard surface, a flat one a plane. A flat base takes conic 0.

        Args:
            handle: A handle returned by load_lens or new_lens.
            index: The surface, between the object and the image surface. It
                must be a plane, a standard surface or an even asphere.
            coefficients: 0 to 8 finite numbers.

        Returns:
            ``changed`` (the row, re-read from the lens), ``readback``, the
            system check and any ``warnings``.

        Raises:
            ValueError: ``[unknown_handle]``; ``[out_of_range]`` for an index
                outside the lens or more than 8 terms; ``[bad_input]`` for the
                object or image surface and for ``coefficients`` that is not a
                list of finite numbers; ``[optic_refused]`` for another
                geometry type and for an even asphere with an r^2 term;
                ``[no_effect]`` when the surface already has these terms.
        """
        with self._exclusive():
            original = self._get(handle)
            count = len(original.surfaces)
            position = _index("index", index)
            if position < 0 or position >= count:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"index must be between 0 and {count - 1}, got {position}.",
                )
            if position in (0, count - 1):
                raise refuse(
                    Refusal.BAD_INPUT,
                    "the object and image surfaces take no aspheric terms, got "
                    f"index {position}.",
                    fix=f"pass an index between 1 and {count - 2}",
                )
            terms = _asphere_terms(coefficients)
            geometry = original.surfaces[position].geometry
            if type(geometry) not in (Plane, StandardGeometry, EvenAsphere):
                raise refuse(
                    Refusal.OPTIC_REFUSED,
                    f"surface {position} is a {type(geometry).__name__}; only a "
                    "plane, a standard surface or an even asphere can take the "
                    "terms.",
                )
            if _r2_term(geometry) != 0:
                raise refuse(
                    Refusal.OPTIC_REFUSED,
                    f"surface {position} has an r^2 term, which this tool cannot "
                    "keep or remove; the surface stays as it is.",
                )
            lens = copy.deepcopy(original)
            with _fail_as(f"could not change surface {position}"):
                surface = lens.surfaces[position]
                current = surface.geometry
                aspheric = type(current) is EvenAsphere
                radius = _scalar(current.radius)
                flat = math.isinf(radius)
                conic = 0.0 if flat else _scalar(getattr(current, "k", 0.0))
                if not terms:
                    unchanged = not aspheric
                    if aspheric:
                        surface.geometry = (
                            Plane(current.cs)
                            if flat
                            else StandardGeometry(current.cs, radius, conic)
                        )
                else:
                    stored = [0.0, *terms]
                    unchanged = aspheric and stored == [
                        _scalar(c) for c in current.coefficients
                    ]
                    if aspheric:
                        current.coefficients = stored
                        if flat:
                            lens.updater.set_conic(0.0, position)
                    else:
                        surface.geometry = EvenAsphere(
                            current.cs, radius, conic, coefficients=stored
                        )
                changed = _row(lens, position)
            return self._finish_edit(handle, lens, changed, unchanged=unchanged)

    def image_solve(self, handle: str) -> dict[str, Any]:
        """Move the image surface to paraxial focus.

        The image surface slides along the last gap until the paraxial marginal
        ray crosses the axis there. The call never refuses because it happens to
        move nothing; it reports how far the surface moved.

        Args:
            handle: A handle returned by load_lens or new_lens.

        Returns:
            ``changed`` (the last thickness before and after, and ``delta_mm``),
            ``readback``, the system check and any ``warnings``.
        """
        with self._exclusive():
            original = self._get(handle)
            count = len(original.surfaces)
            if count < 3:
                raise refuse(
                    Refusal.BAD_INPUT,
                    "image_solve needs at least one optical surface between the "
                    "object and the image surface.",
                    fix="insert one first with insert_surface",
                )
            if _stop_index(original) is None:
                raise refuse(
                    Refusal.OPTIC_REFUSED,
                    "image_solve needs a stop to trace the paraxial marginal ray.",
                    fix="set one with insert_surface or set_surface (is_stop=True)",
                )
            gap_before = _scalar(original.surfaces[count - 2].thickness)
            lens = copy.deepcopy(original)
            with _fail_as("image_solve failed"):
                lens.updater.image_solve()
            gap_after = _scalar(lens.surfaces[count - 2].thickness)
            if not math.isfinite(gap_after):
                raise refuse(
                    Refusal.OPTIC_REFUSED,
                    "image_solve could not place the image surface: the lens is "
                    "afocal, so the paraxial marginal ray never crosses the axis.",
                    fix="give the lens optical power first, then run image_solve",
                )
            changed = json_safe(
                {
                    "last_thickness_mm": gap_after,
                    "last_thickness_before_mm": gap_before,
                    "delta_mm": gap_after - gap_before,
                }
            )
            return self._finish_edit(handle, lens, changed, unchanged=False)

    def scale_lens(self, handle: str, efl: float) -> dict[str, Any]:
        """Scale the whole lens to a target effective focal length.

        Radii, thicknesses and the aperture are scaled by ``efl / f2``, so the
        F/# is unchanged. A target whose scale factor would not be a finite
        non-zero number, or whose scaling leaves a non-finite EFL, F/# or
        aspheric coefficient, is
        refused ``[optic_refused]`` with the handle unchanged. On a zoom lens
        the gaps of every position are scaled by the same factor, ``efl`` is
        that of position 0, and a factor that leaves a moving gap not finite or
        equal at every position is refused the same way. Fields given as heights,
        of the object or the image, are scaled too, and so is the object distance
        of a near object, so magnification and angles stay; set the brief's
        aperture, distance and fields after it. A factor that would leave the
        distance or the heights not finite is refused ``[optic_refused]``.

        Args:
            handle: A handle returned by load_lens or new_lens.
            efl: The target effective focal length in mm. It must be finite and
                keep the sign of the lens's own focal length.

        Returns:
            ``changed`` (the scale factor, the EFL, the F/# and the aperture
            before and after, re-read from the lens), ``readback`` (the
            surfaces, with the re-read ``efl_mm`` and ``fno``), the system
            check and any ``warnings``. With fields by height ``changed`` also has
            ``field_max_mm_before`` and ``field_max_mm``, for a near object
            ``object_distance_mm_before`` and ``object_distance_mm``; an
            ``object_scaled`` warning (near object) or a ``field_scaled`` one
            (fields by height at infinity) says so. A mounting rim is not scaled;
            a ``rim_kept`` warning says so for a margin above 0. On a zoom lens also
            ``positions``, as set_zoom answers them.
        """
        with self._exclusive():
            original = self._get(handle)
            target = _number("efl", efl)
            if target == 0:
                raise refuse(Refusal.OUT_OF_RANGE, "efl must not be 0.")
            definition = original.fields.field_definition
            by_height = (
                definition is not None and type(definition).__name__ != "AngleField"
            )
            near = _has_finite_object(original)
            with _fail_as(
                "scale_lens needs first order",
                fix="set a stop, aperture, field and wavelength first "
                "(insert_surface/set_surface and set_system)",
            ):
                f2 = _scalar(original.paraxial.f2())
                fno_before = _scalar(original.paraxial.FNO())
            if not math.isfinite(f2) or f2 == 0:
                raise refuse(
                    Refusal.OPTIC_REFUSED,
                    f"the lens is afocal or has no power (f2 = {json_safe(f2)} mm), "
                    "so it cannot be scaled to a target EFL.",
                    fix="give the lens power first",
                )
            if target * f2 < 0:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"efl must keep the sign of the lens's focal length "
                    f"(f2 = {f2} mm), got {target} mm.",
                )
            scale = target / f2
            if not math.isfinite(scale) or scale == 0:
                raise refuse(
                    Refusal.OPTIC_REFUSED,
                    f"the scale factor to reach efl {target} mm from f2 {f2} mm "
                    f"would be {json_safe(scale)}; the handle is unchanged.",
                    fix="pass a target efl closer to the lens's current focal length",
                )
            zoom = self._zooms.get(handle)
            # before scale_system, so that a gap that is not finite is refused by name
            for surface in () if zoom is None else zoom.surfaces:
                gap = _scalar(original.surfaces[surface].thickness)
                if not math.isfinite(gap * scale):
                    raise _scaled_gap_refusal(surface)
            lost = None
            if near:
                # read as scale_system reads it
                distance = _scalar(original.surfaces.get_thickness(0))
                if not math.isfinite(distance * scale):
                    lost = "object distance"
            if lost is None and by_height:
                heights = (
                    (_scalar(field.x) * scale, _scalar(field.y) * scale)
                    for field in original.fields
                )
                if not all(math.isfinite(x * x + y * y) for x, y in heights):
                    lost = "field heights"
            if lost is not None:
                raise refuse(
                    Refusal.OPTIC_REFUSED,
                    f"the {lost} scaled by {scale} would not be finite; the handle "
                    "is unchanged.",
                    fix="pass a target efl closer to the lens's current focal length",
                )
            lens = copy.deepcopy(original)
            with _fail_as("scale_lens could not scale the system"):
                aperture_before = _aperture(original)
                # scale_system leaves the fields: heights are lengths of the lens
                # too, and scaled here its angles stay
                if by_height:
                    for field in lens.fields:
                        field.x = _scalar(field.x) * scale
                        field.y = _scalar(field.y) * scale
                lens.updater.scale_system(scale)
                if not all(
                    math.isfinite(_scalar(c))
                    for s in lens.surfaces
                    if isinstance(s.geometry, EvenAsphere)
                    for c in s.geometry.coefficients
                ):
                    raise refuse(
                        Refusal.OPTIC_REFUSED,
                        "scaling left a non-finite aspheric coefficient; the "
                        "handle is unchanged.",
                        fix="pass a target efl closer to the lens's current focal "
                        "length",
                    )
                if zoom is not None:
                    zoom = Zoom(
                        zoom.names,
                        zoom.surfaces,
                        tuple(
                            {s: gap * scale for s, gap in row.items()}
                            for row in zoom.gaps
                        ),
                    )
                    for surface in zoom.surfaces:
                        gaps = [
                            _scalar(lens.surfaces[surface].thickness),
                            *(row[surface] for row in zoom.gaps),
                        ]
                        if (
                            not all(map(math.isfinite, gaps))
                            or max(gaps) - min(gaps) <= _EQUAL_GAP_TOL
                        ):
                            raise _scaled_gap_refusal(surface)
                efl_after = _scalar(lens.paraxial.f2())
                fno_after = _scalar(lens.paraxial.FNO())
                if not math.isfinite(efl_after) or not math.isfinite(fno_after):
                    raise refuse(
                        Refusal.OPTIC_REFUSED,
                        "scaling left a non-finite EFL or F/# (EFL "
                        f"{json_safe(efl_after)} mm, F/# {json_safe(fno_after)}); "
                        "the handle is unchanged.",
                        fix="pass a target efl closer to the lens's current focal "
                        "length",
                    )
                aperture_after = _aperture(lens)
                moved, warning = (
                    _scaled_with_lens(original, lens, near, by_height)
                    if near or by_height
                    else ({}, None)
                )
            changed = json_safe(
                {
                    "scale_factor": scale,
                    "efl_mm_before": f2,
                    "efl_mm": efl_after,
                    "fno_before": fno_before,
                    "fno": fno_after,
                    "aperture_before": aperture_before,
                    "aperture": aperture_after,
                    **moved,
                }
            )
            unchanged = abs(scale - 1.0) < 1e-9
            # an unchanged lens is refused by _finish_edit, without rows
            rows = None
            if zoom is not None and not unchanged:
                rows = _zoom_rows(lens, zoom)
            result = self._finish_edit(
                handle, lens, changed, unchanged=unchanged, zoom=zoom
            )
            result["readback"]["efl_mm"] = json_safe(efl_after)
            result["readback"]["fno"] = json_safe(fno_after)
            if warning is not None:
                result["warnings"].append(warning)
            kept = self._rims.get(handle)
            if kept is not None and kept.margin_mm > 0:
                result["warnings"].append(
                    "rim_kept: the mounting rim is not scaled, its margin is still "
                    f"{kept.margin_mm:g} mm; set_system with rim gives the lens "
                    "another. Tell the user."
                )
            if rows is not None:
                result["positions"] = rows
            return result

    def build_lens(
        self,
        handle: str,
        surfaces: list[dict[str, Any]],
        system: dict[str, Any] | None = None,
        object_distance: float | str = "Infinity",
    ) -> dict[str, Any]:
        """Build a whole surface table, and optionally the system, in one call.

        Every row is checked first and the table is built on a copy: if any row
        is bad the lens is left exactly as it was. The rows become the surfaces
        between the object and the image surface, in order, replacing whatever
        was there; the last row's thickness is the gap to the image surface.

        The rows replace the interior surfaces, so the stop of a lens that
        already has one is removed unless a row marks it: when the lens has a
        stop, one row must set ``is_stop=True`` (the stop can move but never be
        unset); a lens that is still being built may be built with no stop row.
        With ``system`` omitted the lens keeps its aperture, fields and
        wavelengths.

        Args:
            handle: A handle returned by load_lens or new_lens.
            surfaces: 1 to 60 rows, each a dict with "radius" (mm, or
                "Infinity"/"-Infinity"), "thickness" (mm) and "material" ("air",
                a glass name or [name, catalog], or [name, author] for a material
                with several data sets, such as ["Ge", "Burnett"]), and optionally
                "conic" and "is_stop". At most one row may set ``is_stop``.
            system: Optional keyword arguments for set_system, including
                aperture_type, aperture_value, field_type, fields, wavelengths
                and primary_index, plus the optional weights, vignetting,
                ray_aiming and rim.
            object_distance: The object distance in mm, or "Infinity" (default);
                "-Infinity" is refused.

        Returns:
            ``changed`` and ``readback`` both hold the table as it was re-read
            from the lens (``readback`` also carries ``system``, the system
            re-read, when ``system`` is given), with the system check and any
            ``warnings``: a ``glass_range`` warning names a glass used at a
            wavelength outside its data.
        """
        with self._exclusive():
            original = self._get(handle)
            values = None
            rim = None
            held = self._rims.get(handle)
            if system is not None:
                if not isinstance(system, dict):
                    raise refuse(
                        Refusal.BAD_INPUT,
                        f"system must be a dict of the set_system arguments, got "
                        f"{system!r}.",
                    )
                unknown = sorted(set(system) - set(_SYSTEM_KEYS), key=str)
                if unknown:
                    raise refuse(
                        Refusal.BAD_INPUT,
                        f"system has unknown keys {unknown}; the keys are "
                        f"{', '.join(_SYSTEM_KEYS)}.",
                    )
                missing = [key for key in _SYSTEM_REQUIRED if key not in system]
                if missing:
                    raise refuse(
                        Refusal.BAD_INPUT,
                        f"system must give {', '.join(missing)}; the keys are "
                        f"{', '.join(_SYSTEM_KEYS)}.",
                    )
                rim = system.get("rim")
                values = self._system_values(
                    **{key: value for key, value in system.items() if key != "rim"}
                )
            new_rim = _new_rim(rim, held, "rim")
            band = _band(
                original.wavelengths.get_wavelengths()
                if values is None
                else values["wavelengths"]
            )
            rows = _rows(surfaces, band)
            if _stop_index(original) is not None and not any(
                row["is_stop"] for row in rows
            ):
                raise refuse(
                    Refusal.STOP_UNSET,
                    "the lens already has a stop and no row sets is_stop, which "
                    "would remove it.",
                    fix="mark one row is_stop; the stop can move but never be unset",
                )
            distance = _length("object_distance", object_distance, allow_infinite=True)
            _refuse_behind(distance)
            lens = copy.deepcopy(original)
            ended: list[str] = []
            with _fail_as("build_lens could not apply the table"):
                before = _lens_signature(original)
                # Set the object distance first: a previous "-Infinity" folded the
                # chain off +z, and the rebuild inside the removals below would
                # then refuse even though this call is unfolding it again.
                lens.updater.set_thickness(distance, 0)
                if values is not None:
                    self._apply_system(lens, values)
                    ended = _end_telecentric(lens)
                while len(lens.surfaces) > 2:
                    lens.surfaces.remove(index=1)
                for position, row in enumerate(rows, start=1):
                    lens.surfaces.add(
                        index=position,
                        surface_type="standard",
                        radius=row["radius"],
                        thickness=row["thickness"],
                        conic=row["conic"],
                        material=row["material"],
                        is_stop=row["is_stop"],
                    )
                changed = _table(lens)[1:-1]
                same_surfaces = _lens_signature(lens) == before
                system_readback = _readback(lens) if values is not None else None
                same_system = system_readback is None or system_readback == _readback(
                    original
                )
            # the new surfaces hold no mirror, so a rim is never refused here
            unchanged = same_surfaces and same_system and not ended and new_rim == held
            glass = glass_range_warnings(lens)
            result = self._finish_edit(handle, lens, changed, unchanged=unchanged)
            self._set_rim(handle, new_rim)
            if system_readback is not None:
                _tell_rim(system_readback, new_rim)
                result["readback"]["system"] = system_readback
            result["warnings"] += [*ended, *glass]
            return result

    def verify_lens(self, handle: str, position: int | None = None) -> dict[str, Any]:
        """Verify the lens as a system, with what check_lens does not cover.

        The fields are by angle, paraxial image height, object height or real
        image height; the object is at infinity or at a finite distance. The
        aperture is EPD, imageFNO, or objectNA for an object at a finite distance
        in air; a lens set as telecentric in object space needs objectNA and
        fields by height, and a ``telecentric`` warning says when its stop does
        not make it so.

        The helpers trace the chief ray, the marginal ring and a hexapolar
        bundle at the fields 0, 0.7 and 1.0 of the lens's own full field, at
        every wavelength, and compute each element's edge thickness from the
        traced semi-diameters: at the beam, or at the rim when the lens has one
        (set_system). Those are of the beam that fills the real stop:
        a lens with paraxial ray aiming is traced a second time with robust
        aiming, and the sizes are of that trace alone when none of its rays is
        lost, else the larger of both. A ``real_aiming`` warning says that the
        second trace failed, so that the sizes are those of the paraxial aiming,
        whose beam can be narrower. A lens that lets in less than 99 % of the axial
        beam its aperture asks for, by robust aiming, fails the check
        ``axial_beam``. The lens is read, never changed, and a check
        that could not be judged is reported as ``not_evaluated`` with its reason
        rather than as a failure. An air
        space between elements whose on-axis or edge thickness is 0 or less
        (the elements touch or cross) fails verify. A ``stop_in_glass`` warning
        says that a free stop stands in the glass next to it, at the beam or at
        the rim, and leaves the verdict as it is. Centre and edge are checked,
        not the zones between them on an aspheric element. An air gap is judged at
        the beam, or at the rim when the lens has one (set_system).
        On a folded lens the checks run as always and ``warnings`` has a
        ``fold`` entry. An element has one size, so on a zoom each position is
        judged with the largest semi-diameter of every surface over all
        positions.

        Args:
            handle: A handle returned by load_lens or new_lens.
            position: On a zoom lens, the one position to judge; null judges all
                of them.

        Returns:
            ``verdict`` (``pass``, ``fail`` or ``refused``, the helper's own
            three values), ``why``, ``checks`` (each with ``name``, ``status``
            of ``pass``, ``fail`` or ``not_evaluated``, ``why``, and a
            ``code`` and a ``fix`` on a row that was not evaluated),
            ``warnings`` (a ``glass_range`` one, once for the whole lens, names
            a glass used at a wavelength outside its data; a ``vignetting_factors``
            warning names the fields whose factors change the pupil),
            ``vignetted_fraction`` (the share of pupil rays lost per traced
            field) and ``semi_diameters`` (the traced clear semi-diameter in mm
            per surface). With a rim also ``rim`` (``margin_mm`` and ``ratio``).
            With a position, also ``position`` (``index`` and
            ``name``). A zoom lens with no position answers ``verdict`` (``fail``
            if any position fails, else ``refused`` if any is refused, else
            ``pass``), ``why``, ``positions`` (each with ``index``, ``name`` and
            the report above) and ``warnings`` (all of them, each with its
            position's name; ``glass_range`` and ``vignetting_factors`` stand there
            once, without a position's name, before ``zoom_sizes``, and not in the
            positions' own lists). On a zoom, with and without a position, there is also
            ``largest_semi_diameters`` (per surface, over all positions;
            ``semi_diameters`` stays what the position's own beam needs), and one
            ``zoom_sizes`` entry at the end of ``warnings`` names a position that
            could not be traced or judged, so has no part in them, and, with a
            position, another one whose sizes are of the paraxial aiming only.

        Raises:
            ValueError: ``[no_stop]`` when the lens has no aperture stop;
                ``[bad_input]`` or ``[out_of_range]`` for the position.
        """
        with self._exclusive():
            self._get(handle)
            zoom = self._zooms.get(handle)
            rim = self._rims.get(handle)
            if zoom is None or position is not None:
                lens, where = self._position(handle, position)
                if where is None:
                    result = assess.verify_result(lens, rim=rim)
                    result["warnings"] += glass_range_warnings(lens)
                    result["warnings"] += vignetting_warnings(lens)
                    _tell_rim(result, rim)
                    return result
                sizes, missing, narrow, beams = self._zoom_sizes(handle)
                result = assess.verify_result(
                    lens, sizes, beams=beams[where["index"]], rim=rim
                )
                _tell_rim(result, rim)
                result["warnings"] += glass_range_warnings(lens)
                result["warnings"] += vignetting_warnings(lens)
                result["position"] = where
                others = [name for name in narrow if name != where["name"]]
                _add_zoom_sizes(result, sizes, missing, others)
                return result
            sizes, missing, _, beams = self._zoom_sizes(handle)
            reports = []
            for index in range(len(zoom.names)):
                lens, where = self._position(handle, index)
                report = assess.verify_result(lens, sizes, beams=beams[index], rim=rim)
                reports.append({**where, **report})
            verdicts = {report["verdict"] for report in reports}
            failed = [r for r in reports if r["verdict"] != "pass"]
            result = {
                "verdict": next(
                    (v for v in ("fail", "refused") if v in verdicts), "pass"
                ),
                "why": "; ".join(f"{r['name']}: {r['why']}" for r in failed)
                or f"all {len(reports)} positions pass",
                "positions": reports,
                "warnings": [
                    f"{r['name']}: {text}" for r in reports for text in r["warnings"]
                ],
            }
            # once for the whole lens: the positions share glasses, wavelengths
            # and fields
            result["warnings"] += glass_range_warnings(self._get(handle))
            result["warnings"] += vignetting_warnings(self._get(handle))
            # each position's own warning is in the list already
            _add_zoom_sizes(result, sizes, missing, [])
            _tell_rim(result, rim)
            return result

    def evaluate(
        self,
        handle: str,
        metrics: list[str],
        fields: list[float] | None = None,
        frequencies: list[float] | None = None,
        position: int | None = None,
    ) -> dict[str, Any]:
        """Measure metrics on the lens, one row per metric and field.

        The metrics are the helpers' own names, and one definition each:
        ``efl_mm``, ``bfd_mm``, ``total_track_mm`` and ``fno`` are paraxial and
        come back once with ``field`` null; ``working_fno`` is traced, on axis at
        the primary wavelength, also once; ``min_edge_glass_mm`` is traced, not
        paraxial, also once: the smallest edge thickness of all glasses, as
        ``verify_lens`` reads it: at the beam, or at the rim when the lens has one
        (set_system).
        ``min_center_glass_mm`` (all glasses), ``min_center_air_mm`` and
        ``min_edge_air_mm`` (air between two elements, as ``verify_lens``: without
        a rim a stop inside is summed and the edge is at the smaller of their two
        beams; with a rim it is at the rim, and a free stop counts as a face) come
        once each; only axis and edge are read, not an air space that is smallest in
        between.
        ``rms_spot_um`` (all colors),
        ``rms_wfe_waves``, ``rms_wfe_poly_waves``, ``distortion_pct``,
        ``lateral_color_um``, ``relative_illumination`` and
        ``chief_ray_angle_deg`` are measured once per field fraction;
        ``mtf_poly`` once per field fraction and per frequency. ``rms_wfe_waves``
        sees one color and does not see lateral color; a limit called
        polychromatic needs ``rms_wfe_poly_waves``, all wavelengths together with
        the lens's weights, which is what Zemax gives for RWCE with all
        wavelengths. ``chief_ray_angle_deg`` is the angle between the chief ray and
        the normal of the image surface, at the primary wavelength.
        ``rms_spot_um`` and ``rms_wfe_waves`` count every part of the
        pupil by its area (Gaussian quadrature). The lens is its own system: its
        aperture, fields, object distance, wavelengths and primary are read from it,
        so a lens you
        have just built can be measured without a criteria file. The fields are
        by angle, paraxial image height, object height or real image height; the
        object is at infinity or at a finite distance. ``fno`` is focal length
        over entrance pupil, not the working F/#; ``working_fno`` is the F/# of the
        traced cone, the working one, and is refused where the lens has no single
        one. A metric the lens cannot give
        is a row with a null value and its reason, never a failed call. On a
        folded lens only ``efl_mm`` and ``fno`` have values.

        Args:
            handle: A handle returned by load_lens or new_lens.
            metrics: 1 to 17 metric names, from ``efl_mm``, ``bfd_mm``,
                ``total_track_mm``, ``fno``, ``working_fno``,
                ``min_edge_glass_mm``, ``min_center_glass_mm``,
                ``min_center_air_mm``, ``min_edge_air_mm``,
                ``rms_spot_um``, ``rms_wfe_waves``, ``rms_wfe_poly_waves``,
                ``mtf_poly``, ``distortion_pct``, ``lateral_color_um``,
                ``relative_illumination`` and ``chief_ray_angle_deg``.
            fields: Field fractions in [0, 1], 1 to 12 of them. Omit to measure
                the lens's own field fractions.
            frequencies: Spatial frequencies in line pairs per mm, 1 to 8 of
                them, each greater than 0. Required when ``metrics`` names
                ``mtf_poly``; ignored by the other metrics of the same call.
            position: On a zoom lens, the position to measure; null is position
                0, and the answer then has ``position`` (``index`` and ``name``).

        Returns:
            ``rim`` (``margin_mm`` and ``ratio``, only for a lens that has one),
            ``system`` (what the metrics were measured against) and ``rows``,
            each with ``metric``, ``field``, ``frequency`` (``mtf_poly`` only),
            ``value``, ``unit``, ``basis``, ``why``, ``code``, ``fix`` and the
            ``by_wavelength`` wavefront breakdown with the reason it is missing
            (the breakdown is for ``rms_wfe_waves`` rows only, else both null);
            and ``warnings``, empty unless lateral color, or a blur too wide
            for the PSF window, makes an ``mtf_poly`` value unreliable, ray
            aiming matters, ``fno`` is asked of a lens with a finite object,
            fields have vignetting factors (a ``vignetting_factors`` warning names
            them), or ``min_edge_glass_mm`` or ``min_edge_air_mm`` brings a
            ``real_aiming`` or ``zoom_sizes`` one, or with the glass edge, or
            with a rim either edge, an ``edge_rim`` one, as in ``verify_lens``.
            When the lens is traced for either metric, a zoom has
            ``largest_semi_diameters`` too, and its edges are judged with them.
            The ``basis`` of an unreliable row says so
            too, and each has one warning. One ``ray_aiming`` warning says when rays
            aimed at the real stop instead of the paraxial pupil
            move a spot, a wavefront, ``working_fno``, a chief-ray angle or the spot
            behind an MTF by more than 5 %, and names what was "Not compared" because
            iterative aiming gave no value; values stay as measured. One
            ``paraxial_fno`` warning when ``fno`` is asked of a lens with a finite
            object. Tell the user every warning.

        Raises:
            ValueError: ``[bad_input]`` for a metric list or an argument that is
                not of the kind asked for, or ``mtf_poly`` without frequencies;
                ``[unknown_name]`` for a metric outside that set, listing the
                valid names; ``[out_of_range]`` for a list of the wrong size or
                a value outside its range; ``[no_stop]`` or
                ``[unsupported_system]`` from the lens itself.
        """
        with self._exclusive():
            lens, where = self._position(handle, position)
            rim = self._rims.get(handle)
            traced = None
            if where is not None:
                names = assess.check_evaluate(lens, metrics, fields, frequencies)[0]
                if assess.needs_trace(lens, names, rim):
                    traced = self._zoom_sizes(handle)
            if traced is None:
                result = assess.evaluate_result(
                    lens, metrics, fields, frequencies, rim=rim
                )
            else:
                sizes, missing, narrow, beams = traced
                result = assess.evaluate_result(
                    lens,
                    metrics,
                    fields,
                    frequencies,
                    sizes,
                    beams=beams[where["index"]],
                    rim=rim,
                )
            _tell_rim(result, rim)
            result["warnings"] += vignetting_warnings(lens)
            if where is not None:
                result["position"] = where
            if traced is not None:
                others = [name for name in narrow if name != where["name"]]
                _add_zoom_sizes(result, sizes, missing, others)
            return result

    def grade(
        self, handle: str, criteria_path: str, position: int | None = None
    ) -> dict[str, Any]:
        """Grade the lens against a criteria file inside the root directory.

        The helpers' ``grade``: it first verifies the lens against the
        criteria's own system (aperture, field, object distance and
        wavelengths), and only then
        measures every graded row and compares it with its threshold. A lens
        that does not verify is not measured at all: its rows are refused with
        the system's reason. The file is read once, and ``criteria_sha256`` is
        the hash of exactly the bytes that were graded. On a folded lens every
        graded row but ``efl_mm`` and ``fno`` is refused. A criteria file takes
        its full field by angle ("field_type": "angle" with "field_max_deg") or by
        paraxial image height, object height or real image height
        ("paraxial_image_height", "object_height" or "real_image_height" with
        "field_max_mm"); a lens with another field type gets the verdict refused.
        The object is at infinity or at a finite distance. For a near object the
        file's system has "object_distance_mm", the distance to the first
        surface, and "object_distance_rel_tol", both or neither; without them
        the object is at infinity, and a lens with its object elsewhere fails. A
        zoom with one image size at every position is graded with a height file,
        position by position; where the task asks for an F-number and it differs
        between the positions, each needs a file with its own. The file's
        "aperture_type" is "FNO" (paraxial, focal length over entrance pupil),
        "EPD", or "objectNA" for a near object in air.
        On a zoom the system check uses the largest semi-diameter of
        every surface over all positions, as verify_lens does. The system
        check's sizes are of the beam that fills the real stop, as in
        verify_lens; a ``real_aiming`` entry in ``system.warnings`` says that
        they are those of the paraxial aiming, whose beam can be narrower.
        RMS spot and wavefront rows count every part of the pupil by its area
        (Gaussian quadrature).

        Args:
            handle: A handle returned by load_lens or new_lens.
            criteria_path: A ``.json`` criteria file inside the server's root
                directory, as ``load_lens`` takes a lens file.
            position: On a zoom lens, the position to grade; null is position 0,
                and the answer then has ``position`` (``index`` and ``name``).

        A ``min_edge_glass_mm`` or ``min_edge_air_mm`` row (comparator "ge")
        holds a floor on the edge of every glass, or of the air between every two
        elements, with the numbers of verify_lens's edge checks, which
        themselves fail only at 0. They are read at the beam, or at the rim: the
        one of the criteria file's ``system`` ("rim": {"margin_mm": 0.5,
        "ratio": 0.9}, one or both), else the lens's (set_system). With a rim the
        air row also holds a free stop off the glass next to it. A
        ``rim_differs`` warning says that the file's rim is not the lens's.

        Returns:
            ``rim`` (``margin_mm`` and ``ratio`` of the rim the edges were judged
            at, only when there is one), ``verdict``, ``why``, ``approved``
            (whether the criteria were
            approved), ``criteria_sha256``, ``system`` (the system report, in
            the same shape verify_lens returns) and ``rows``, each with
            ``criterion_id``, ``metric``, ``klass``, ``verdict`` (``pass``,
            ``fail``, ``refused`` or ``not_graded``), ``value``, ``threshold``,
            ``comparator``, ``basis``, ``why``, and a ``code`` and a ``fix``
            on a refused row; and ``warnings``. A required or target MTF row
            that lateral color, or a blur too wide for the PSF window, makes
            unreliable is not graded: it is ``refused`` with its ``value`` kept,
            ``why`` and the overall ``why`` say so, and it has one warning, to be
            told to the user. One ``ray_aiming`` warning says when rays aimed at
            the real stop instead of the paraxial pupil move a
            spot, a wavefront, ``working_fno``, a chief-ray angle or the spot
            behind an MTF by more than 5 %, and names what was "Not compared" because
            iterative aiming gave no value; values and verdicts stay as they are. One
            ``paraxial_fno`` warning when the lens has a finite object, the system
            check passed, and a graded row measures ``fno`` or the file's
            ``aperture_type`` is FNO; tell the user. A ``vignetting_factors``
            warning names the fields whose factors change the pupil. On a zoom there
            is also ``largest_semi_diameters``,
            and ``warnings`` ends with a ``zoom_sizes`` entry naming the positions
            that could not be traced or judged, and the other positions whose sizes
            are of the paraxial aiming only, when there are any.

        Raises:
            ValueError: ``[no_stop]`` before the file is even read; then
                ``[outside_root]``, ``[not_found]``, ``[is_directory]`` or
                ``[bad_file_type]`` for the path, and ``[bad_input]`` for a file
                that cannot be read or is not valid criteria.
        """
        with self._exclusive():
            lens, where = self._position(handle, position)
            assess.require_stop(lens)
            target, raw = self._resolve_criteria(criteria_path)
            mount = {"rim": self._rims.get(handle), "handle": handle}
            if where is None:
                result = assess.grade_result(lens, raw, str(target), **mount)
                result["warnings"] += vignetting_warnings(lens)
                return result
            sizes, missing, narrow, beams = self._zoom_sizes(handle)
            result = assess.grade_result(
                lens, raw, str(target), sizes, beams=beams[where["index"]], **mount
            )
            result["warnings"] += vignetting_warnings(lens)
            result["position"] = where
            others = [name for name in narrow if name != where["name"]]
            _add_zoom_sizes(result, sizes, missing, others)
            return result

    def render_layout(
        self,
        handle: str,
        fields: str | list[int] = "all",
        wavelengths: str | list[int] = "primary",
        num_rays: int = 5,
        max_size: int = 1100,
        position: int | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        """Draw the labelled 2D layout of the lens and return the picture.

        This tool is for form: read numbers from describe_lens, not from
        the picture. A picture stays in the conversation and costs context,
        so use a smaller max_size for a quick look. Element outlines are
        drawn by Optiland from the surface apertures; the labels, the
        footer disclosures and the blocked-ray count are this tool's own.
        The lens under the handle is never drawn or traced: the picture
        comes from a NumPy rebuild of it, and ``lens_digest`` is taken from
        the session's lens before anything is drawn. Nothing is written to
        disk: the picture is returned only. On a zoom the elements are drawn
        as large as the position's own beam needs, which ``disclosures`` says.
        A finite flat object far in front of an on-axis lens is left outside
        the picture, its rays cut at the edge, when that draws the lens at least
        1.5 times as large; ``disclosures`` then says ``object_side_cut``.

        Args:
            handle: A handle returned by load_lens or new_lens.
            fields: "all" (at most 5 fields are drawn; a lens with more
                draws a 5-field subset and discloses it) or a list
                of at most 5 field indices (0-based).
            wavelengths: "primary" (the primary wavelength only) or a list
                of at most 3 wavelength indices (0-based).
            num_rays: Rays per drawn field and wavelength, 1 to 11.
            max_size: Width of the picture in pixels, 600 to 1600.
            position: On a zoom lens, the position to draw; null is position 0.
                The summary then has ``position`` (``index`` and ``name``), and
                ``lens_digest`` is that of the position's lens.

        Returns:
            The pair ``(summary, png)``: ``png`` is the PNG bytes and
            ``summary`` carries ``png_sha256``, ``width_px``, ``height_px``,
            ``lens_digest``, ``labels``, ``stop_surface``,
            ``image_surface``, ``disclosures``, ``rays_blocked``, ``fill``
            and ``max_size``.

        Raises:
            ValueError: ``[unknown_handle]``; ``[bad_input]`` for a
                ``fields``, ``wavelengths``, ``num_rays`` or ``max_size``
                of the wrong kind; ``[out_of_range]`` for an index or size
                outside its bound or a lens over 62 surfaces; ``[no_stop]``
                or ``[unsupported_system]`` for the lens;
                ``[render_failed]`` when the draw raises.
        """
        with self._exclusive():
            lens, where = self._position(handle, position)
            field_indices = _layout_indices(
                "fields",
                fields,
                "all",
                len(lens.fields),
                "field",
                _MAX_LAYOUT_FIELDS,
            )
            wavelength_indices = _layout_indices(
                "wavelengths",
                wavelengths,
                "primary",
                len(lens.wavelengths),
                "wavelength",
                _MAX_LAYOUT_WAVELENGTHS,
            )
            rays = _layout_int("num_rays", num_rays, *_LAYOUT_RAYS_RANGE)
            size = _layout_int("max_size", max_size, *_LAYOUT_SIZE_RANGE)
            if len(lens.surfaces) > _MAX_LAYOUT_SURFACES:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"the lens has {len(lens.surfaces)} surfaces; a layout "
                    f"draws at most {_MAX_LAYOUT_SURFACES} (60 build rows "
                    "plus the object and image surfaces).",
                    fix="reduce the lens to at most 62 surfaces, or render "
                    "a smaller lens",
                )
            _require_drawable_system(lens)
            try:
                digest = lens_digest(lens)
            except Exception as exc:
                raise refuse(
                    Refusal.RENDER_FAILED,
                    f"the lens could not be hashed for the summary: "
                    f"{type(exc).__name__}: {exc}",
                ) from exc
            options = LayoutOptions(
                fields=field_indices,
                wavelengths=wavelength_indices,
                num_rays=rays,
                max_size=size,
            )
            # The draw is the only thing that runs here: no folder is
            # prepared, no target resolved, no temp file written, so neither a
            # refusal nor a failed draw can leave anything behind under the
            # root. The picture reaches the agent as the MCP image alone.
            try:
                picture = render_layout_png(lens, options)
            except Exception as exc:
                raise refuse(
                    Refusal.RENDER_FAILED,
                    f"the layout could not be drawn: {type(exc).__name__}: {exc}",
                ) from exc
            summary = {
                "png_sha256": picture.png_sha256,
                "width_px": picture.width_px,
                "height_px": picture.height_px,
                "lens_digest": digest,
                "labels": [dict(record) for record in picture.labels],
                "stop_surface": picture.stop_surface,
                "image_surface": picture.image_surface,
                "disclosures": [dict(row) for row in picture.disclosures],
                "rays_blocked": picture.rays_blocked,
                "fill": picture.fill,
                "max_size": options.max_size,
            }
            if where is not None:
                summary["position"] = where
                summary["disclosures"].append(
                    {"code": "zoom_sizes", "text": _DRAWN_SIZE_NOTE}
                )
            return summary, picture.png

    def optimize(
        self,
        handle: str,
        variables: list[dict[str, Any]],
        operands: list[dict[str, Any]] | None = None,
        floors: str | dict[str, float | None] | None = "default",
        maxiter: int = 1000,
        max_seconds: float = 60,
        default_merit: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Optimize the lens with Optiland's damped least squares, inside a budget.

        The fields are by angle, paraxial image height, object height or real
        image height; the object is at infinity or at a finite distance. A lens to
        which verify_lens answers "refused" is refused before the run.

        The run is synchronous: it ends at the earliest of the merit's own
        convergence, ``maxiter`` residual evaluations and ``max_seconds`` of
        wall-clock time. Optiland leaves the lens at the best design it
        accepted; this tool keeps that design under the handle only when the
        merit is no worse and the lens still verifies, and otherwise the handle
        keeps the lens it had. Glass and air thicknesses stay above their floors
        unless ``floors`` is null: a floor is a penalty row; when there is no
        default merit it is heavily weighted, so it outweighs a quality row that
        would break it. Floors you give with a default merit are held in two
        stages (see below; on a zoom they are weighed as said there). Rows
        no variable can change — a dummy air gap, or a gap the variables never
        touch — are dropped so a constant penalty cannot swamp the merit; one
        that is already under its floor is reported as a ``floor_violation``
        warning, and the lens that stands under the handle is checked against
        every floor again.
        Whether a run is kept is decided at the beam. A kept lens with a mounting
        rim (set_system) is then checked at the rim, as verify_lens does (one check
        more, 0.5 to 1.6 s, on a zoom with 4 positions 2.6 to 6.4 s, outside
        max_seconds): when it fails there, ``why`` says "the lens verifies at the
        beam, not at the rim" and a ``rim`` warning stands first.
        Everything runs on a copy, so a refusal and a run that is not kept
        both change nothing. A folded lens is refused when floors are not null
        or the merit holds a default merit, a spot, a wavefront or lateral color.

        Two stages. When you give floors as a dict and a default merit, on a plain
        lens outside ramp_aperture, one call makes two runs: up to 70 % of
        ``maxiter`` and ``max_seconds`` with the floors as light as the default
        ones (1 times the merit's weight for spot, 10 times for wavefront), then,
        from the lens the light stage kept, or from the start lens when it kept
        none, the rest with them 100 times heavier. Operand weights do not
        count. The lens of the firm stage is taken when it stands, else that of
        the light one; it stands when the image part of the merit (``quality``)
        is no worse than the start's, or when its floors are less broken than
        the start's. Else the handle keeps its lens. The firm stage is left out
        after a STOP, without budget for it, for a lens that cannot be checked,
        or when it cannot start.

        Second pass. When the run of a plain lens ends converged and budget is
        left, the same call goes on once by itself from the lens that stands,
        with each radius optimized as a curvature and every variable scaled by
        its effect on the merit, and the better lens stands (not inside
        ramp_aperture, not on a zoom). ``second_pass`` tells what that pass did,
        also when only the budget was missing.

        A run that is kept and changed the lens is saved, unasked, as
        ``trail/<NNN>.json`` under the root: the lens after the run with the call
        and its result. load_lens reads it, and in the window File > Open shows
        it with the Optimization panel filled as far as it holds the call (the
        file's ``optivibe_run.not_in_setup`` lists the rest). To use a run again,
        load_lens its file and call this tool with
        ``optivibe_run.arguments``, changed or not (a weight over 3 must be
        lowered first). Dry runs and the steps of
        ramp_aperture are not saved. No tool deletes these files.

        Two floor warnings only report, changing nothing. ``floor_start``, also in the
        dry run, says how many of the kept floors a variable can move the
        starting lens already breaks, and which by the largest share; the
        optimizer may give up image quality to repair them. ``quality_worse``
        says that a kept run with floors left the merit without the floor rows
        more than 1.5 times what it was. Inside ramp_aperture's steps neither is given.

        ``floor_left_out``, also in the dry run and inside ramp_aperture's steps,
        names the edges that no floor holds in this run, because they have no
        value at the beam height used.

        A person watching in the GUI can press STOP; the run then ends with
        stop_reason ``cancelled``. Do not restart a cancelled run unless the
        person asks. STOP ends the run at the optimizer's next evaluation, with
        the lens of its last accepted step; the check of the lens follows,
        which takes some seconds on a zoom. Outside ramp_aperture a
        ``run_stopped`` warning names that step. A cancelled run is judged
        exactly like a run the budget ended: kept when it is no worse and still
        verifies, restored otherwise. While a run goes on, the viewer is sent a
        ``step`` event with the design the optimizer has accepted and a ``run``
        event when the run opens and closes.

        The merit is the sum of the squared weighted residuals of the given
        ``operands`` and, when asked for, Optiland's own per-ray default
        merit (``default_merit``); at least one of the two must be given.
        With ``dry_run`` everything is built on the copy exactly as for a
        real run, but the optimizer never runs and nothing is stored: the
        answer is the list of gates — a finite start, variables that move
        the merit, a stop that can still move — and their details.

        Zoom. A zoom lens is optimized over all its positions in one merit. A
        radius, reciprocal_radius, conic, asphere_coeff or thickness that the
        positions share is one variable for all of them. A thickness variable on
        a gap that moves is one variable per position, each starting from its
        own value and with the row's bounds; ``position`` (the index, from 0)
        makes it the gap of that position alone. An operand with ``position``
        stands on that position, one without on every position; f1 and f2 must
        give one. The default merit is on every position. The run is kept only
        when the merit of all is no worse, every position verifies, each with
        the largest semi-diameter of every surface over all positions, and every
        moving gap still differs between the positions; else lens and table stay
        as they were. Give each position an f2 row with its target. Without them
        the positions can run to one design; their gaps then end equal and the
        run is not kept. Add one total_track row with a target and without a
        position too: it holds the same track at every position. Without it the
        image plane moves between them, and track_moves says so. Floors work on a
        zoom, except ``min_edge_air``. The rows of a gap that stays stand once, on
        position 0, its edges read at the largest semi-diameters of all positions; the
        centre of a moving gap has a row at every position, and a warning on
        such a row says ``at <name>``. The default floors come from the smallest
        |f2| of the positions and are lowered to fit them all. With a default
        merit every floor, given ones too, weighs 1 (spot) or 10 (wavefront)
        times that merit's weight, so it can end a little short and is then a
        floor_violation; without one it is heavily weighted. ``dry_run`` works
        on a zoom too and takes about as long as one step of the run, because
        every variable is tried once. A lens with a pickup or a solve, and a
        folded one, are refused. Every position costs time, three positions
        about four times one: give max_seconds up to 300 and call again. A
        person watching sees all positions.

        A radius variable is for curved surfaces only: on a flat one, or one
        with |radius| of 1e6 mm or more, it is refused; take reciprocal_radius
        there. Use
        reciprocal_radius also for surfaces weaker than about 1000 mm or that
        may change sign; it is not always better. An asphere_coeff variable
        needs a surface set_asphere made aspheric, with at least that many
        terms: coeff 1 is r^4 (the first entry of ``asphere``), coeff 2 is r^6.

        Args:
            handle: A handle returned by load_lens or new_lens, or of a zoom
                that set_zoom made.
            variables: 1 to 60 dicts, each with ``type`` (one of radius,
                thickness, conic, asphere_coeff, reciprocal_radius; radius for
                curved surfaces only, reciprocal_radius for flat and weak ones),
                ``surface`` (an index between 1 and N-2), ``coeff`` (the
                aspheric term number, required for and only for asphere_coeff)
                and the optional ``min`` and ``max`` bounds of the variable
                (in 1/mm for reciprocal_radius; they may span 0); a variable
                that ends on its bound does not read outside it (1/radius may,
                by its last digit). On a zoom
                also the optional ``position``, only on a thickness variable
                of a gap that moves. The limit of 60 also holds for the
                variables spread over the positions.
            operands: 1 to 200 dicts, each with ``name`` (one of Optiland's
                operands, such as "rms_spot_size" or "center_thickness"), that
                operand's own inputs (``surface_number``, ``Hx``, ``num_rays``
                and so on; never ``optic``, which is this lens), ``weight``
                (greater than 0, default 1; work around 1. At most 3, except
                for rows in very small units: lateral_color, boresight, image
                heights, direction cosines, mtf, spot sizes, transverse
                aberrations) and either ``target`` or at least one of ``min``
                and ``max``. Omit it (or pass null) only when
                ``default_merit`` is given; an empty list stays refused. For the
                image use default_merit. Without it an rms_spot_size row with a
                target on the image is answered with a spot_rows warning; one with
                max only is a limit. An rms_spot_size row without
                ``distribution`` gets "uniform" and ``num_rays`` of 12 or more,
                and a spot_pattern warning; so does a row whose named pattern has
                too few rays to be trusted. A row names its operand with ``name``;
                ``type`` is for variables. An rms_spot_size row needs
                ``surface_number`` (-1 is the image). For
                color, "lateral_color" (``Hx``, ``Hy``, ``wavelength``, ``axis``
                "y" or "x", default "y") is one color's chief-ray image height minus the
                primary's in mm, and "rms_wavefront_all" (``Hx``, ``Hy``,
                ``num_rays`` default 6) is the RMS wavefront of all wavelengths
                together in waves, lateral color included. Both protect against
                lateral color; they are no cure for every lens. Such rows of your
                own are needed without the "wavefront" merit. The watch window
                lists them, but its own Run cannot use them. On a zoom also the
                optional ``position``; the limit of 200 also holds for the
                rows spread over the positions. edge_thickness reads both surfaces
                at the larger of their two semi-apertures, often beyond the traced
                beam, so an open air gap can read negative or have no value: read
                min_edge_air_mm with evaluate.
            floors: ``"default"``: a share of the focal length for centre glass,
                centre air and edge glass, lowered to fit the starting lens: 80 %
                of its smallest value of that kind, but not under a third of the
                share, and never more than the lens has. A kind with nothing to
                read, or at 0 or less, gets the full share. The answer's floors
                are the values used. Each call starts from the lens it finds, so
                repeated calls may thin it; pass floors to hold a thickness. Null
                is for none, and a dict of any of min_center_glass,
                min_edge_glass, min_center_air and min_edge_air, each greater
                than 0, REPLACES the defaults.
                Edge floors hold edges at the beam, also on a lens with a rim
                (set_system): they use the size of the beam traced through the
                lens at the start of the run (one trace more for each stage,
                about 1 s, a few seconds on a wide-angle lens, outside
                max_seconds). A floor the lens under the handle breaks, at its
                own beam, is reported as floor_violation.
            maxiter: The budget of residual evaluations, 1 to 100000. A step
                costs one evaluation per variable and one or more for the trial,
                so 1000 is about 30 steps at 30 variables. A run can end a
                little over it. In a run of two stages it is the budget of both
                together.
            max_seconds: Wall-clock budget in seconds, 1 to 300. It is checked
                after every accepted step, so one long evaluation can still
                outlast it. In a run of two stages it is the optimizer's time of
                both together; the checks of the lens come on top. It is the
                budget of both passes too, as maxiter is. On a lens whose steps
                take long (many surfaces, fields by real image height) the
                default leaves no time for the second pass: give 300.
            default_merit: null (no default merit) or a dict with ``kind``
                ("spot" or "wavefront") and the optional ``rings`` (1 to 10,
                default 3), ``arms`` (3 to 36, default 6) and ``weight``
                (greater than 0, default 1). Its rows are added with Optiland's
                own ``add_default_merit`` on the copy, with Optiland's defaults
                for reference, fields and wavelengths. "wavefront" measures
                each wavelength against its own reference; rows are added that
                count the shift of each color from the primary like the tilt it
                is, on a single lens and at every position of a zoom. On a zoom
                also the optional
                ``position_weights``, one number greater than 0 per position
                (default all 1) that multiplies the weight there, so a
                position's share of the merit grows with its square.
            dry_run: Build everything as a real run does, then report the
                gates without running the optimizer and without storing
                anything. A dry run changes nothing and refuses only what a
                real run refuses for the arguments.

        Returns:
            A real run: ``handle``, ``verdict`` (``pass`` when the lens under
            the handle is the optimized one), ``why``, ``merit_before``,
            ``merit_after``, ``quality_before`` and ``quality_after`` (the two
            merits without the floor rows; on a run that is not kept
            ``quality_after``, like ``merit_after``, is the rejected lens's),
            ``gain_pct``, ``stop_reason`` (``time_budget``,
            ``max_iter``, ``converged``, ``no_progress``, ``infeasible``,
            ``cancelled`` or ``stopped``. "converged" with floors you gave need
            not be the end, also after the second pass: call again while the run
            is kept and quality_after still falls), ``budget_reached``,
            ``iterations``, ``evaluations`` (what the call used of
            ``maxiter``, over all passes, stages and measuring; after a STOP up
            to the last accepted step; null when not known), ``run_time_s``,
            ``optimizer_message``, ``floors`` (the floors applied, or null),
            ``warnings`` (among them ``spot_rows``, see ``operands``,
            ``spot_pattern``,
            ``run_stopped`` (see STOP above), ``no_step`` when a passing run
            accepted no step (``why`` then begins with ``no step was accepted``;
            not after a STOP, and not among the warnings of a ramp),
            ``floor_heights_stale`` when the edge
            floors are not read at the beam that fills the stop, ``floor_start``
            when the start broke a floor,
            ``air_crossed`` for a run thrown away because an air gap closed,
            ``lateral_color`` when a kept run, outside ramp_aperture, made the
            chief ray's colors spread further apart at the image,
            ``quality_worse``, ``stop_in_glass`` for the free stop of a kept
            lens, at the beam, or at the rim when the lens has one,
            ``real_aiming`` when the kept lens's edges and air
            gaps could be judged with the paraxial beam only, and
            ``focal_length`` when a kept run, outside ramp_aperture, moved the
            focal length with no f1 or f2 row to set it), ``restored`` (true
            when the handle kept its old lens)
            and ``readback`` (the surfaces re-read from the stored lens), and
            ``trail``, the run's file ("trail/007.json") or null; a
            ``trail_not_saved`` warning says when a kept run could not be
            written.

            ``second_pass``: null, or an object with ``kept`` (its lens stands),
            ``why``, ``stop_reason``, ``iterations``, ``evaluations``,
            ``quality_before`` and ``quality_after`` of that pass alone. The
            other keys speak of the whole call, so ``merit_before`` and
            ``merit_after`` are the two qualities also when the second pass
            stands. Its lens may end a little short of a floor you gave
            (``floor_violation``): run optimize again from here, which brings
            your floors back.

            A run of two stages also has ``stages``, up to four entries with
            ``pass`` (1 or 2), ``floors`` ("light" or "firm"), ``kept`` (by the
            stage's own run),
            ``stop_reason``, ``iterations`` and ``quality_after`` (of what the
            stage reached, kept or not). Its ``merit_before`` and ``merit_after``
            are ``quality_before`` and ``quality_after``, because the stages
            weigh the floors differently. A ``floors_light`` warning says that
            the lens kept is the light stage's, so its floors were held lightly:
            see ``floor_violation``, and run optimize again from there to firm
            them (after a STOP only if the person asks).

            Every answer, a dry run's and a zoom's too, has ``merit_now``:
            what your rows read on the lens under the handle when the call has
            answered, and what each holds of the merit of your rows and the
            default merit, without the floors the tool adds; a row counts with
            the square of its weight (half the weight, a quarter). ``lens``
            says which lens that is ("start" in a dry run, "kept", or
            "restored" for the lens from before the call), ``share_of`` what
            the shares are of, and ``total`` that merit: the run's
            ``quality_after`` on a kept lens, its ``quality_before`` on a
            restored one, the start's in a dry run; an ``edge_thickness`` row
            of yours is read on the stored lens, so with edge floors it can
            differ from the run's.
            ``rows`` has one per operand in the order given, ``index`` as in
            ``operands`` (on a zoom one per operand and ``position`` it stands
            on), with ``name``, ``value`` (null when it cannot be read),
            ``target``, ``min`` and ``max`` as given, ``weight`` and
            ``share_pct``; ``default_merit_pct``, there only with a default
            merit, is the share of it and its color rows. Of more than 40
            rows, told are all outside their min or max or without a value, then
            the largest until 40 are told, and ``rows_left_out`` counts the
            others.
            ``merit_now`` is null when that merit cannot be computed. The
            answer of ramp_aperture and the trail files do not have it.

            A dry run: ``handle``, ``ready`` (no gate failed), ``failing_gate``
            (the first failing gate's name or null), ``gates`` (the ordered
            rows ``merit_finite``, ``variables_move_merit`` when the start is
            finite, and ``stop_free``, each ``{gate, status, detail}`` with
            ``status`` pass, fail or — ``stop_free`` only — warn), ``floors``,
            ``warnings`` and ``readback`` (the session's lens, unchanged).

            A zoom: the keys of a real run (``second_pass`` is null), ``floors``
            those applied, or null,
            and ``readback`` of position 0, and ``positions``, one per position
            with ``index``, ``name``, ``efl_before``, ``efl_after``,
            ``merit_before``, ``merit_after``, ``gaps_before`` and
            ``gaps_after`` (surface number to the gap in mm). The merits of the
            positions add up to ``merit_before`` and ``merit_after``. The
            ``_after`` values are what the run reached, also when it was not
            kept; null when the optimizer raised or a value cannot be read.
            ``warnings`` are, in order: an optional ``rim``; ``zoom_run``;
            ``floor_heights_stale``
            when the beam was not traced at every position; ``spot_rows`` as for
            ``operands``; ``spot_pattern``; ``floor_start``, ``floor_left_out``, then
            ``floor_violation`` and ``floor_check_failed``; ``run_stopped`` or
            ``no_step``; those of the run;
            in a kept run what set_zoom warns of, ``lateral_color``,
            ``quality_worse`` and ``focal_length``. ``trail_not_saved`` stands
            last. ``lateral_color`` and ``focal_length`` are one line each for
            all positions, by the rules of a plain lens; ``focal_length`` looks
            at the positions without an f1 or f2 row.

            A zoom's dry run: the keys of a dry run and ``positions``, one per
            position with ``index``, ``name``, ``efl_before``, ``merit_before``
            and ``gaps_before``. Its ``warnings`` are, in order:
            ``floor_heights_stale``, ``spot_rows``, ``spot_pattern``,
            ``floor_start``,
            ``floor_left_out``, ``floor_violation`` for rows no variable moves,
            and those of the stop.

        Raises:
            ValueError: ``[unknown_handle]``; ``[unsupported_system]`` for a
                lens with no stop, aperture, fields, wavelengths or primary
                wavelength, and for one to which verify_lens answers "refused";
                ``[optic_refused]`` for an asphere_coeff on a
                surface that is not an even asphere and for a radius variable on
                a surface that is flat or has |radius| of 1e6 mm or more;
                ``[unknown_name]`` for a variable type, an operand name or a
                ``default_merit`` kind this tool does not know;
                ``[bad_input]`` and ``[out_of_range]`` for the arguments
                (including neither ``operands`` nor ``default_merit``);
                ``[optic_refused]`` when the default floors need an EFL the
                lens does not have, when a floor or the default merit could
                not be added, and when the starting design cannot be traced
                or an operand cannot be evaluated. On a zoom also
                ``[unsupported_system]`` for a min_edge_air that is not null,
                for a lens with a pickup or a solve and for a folded one.
        """
        with self._exclusive():
            # as given, for the file of a kept run
            arguments = {
                "variables": variables,
                "operands": operands,
                "floors": floors,
                "maxiter": maxiter,
                "max_seconds": max_seconds,
                "default_merit": default_merit,
            }
            original = self._get(handle)
            _require_drawable_system(original)
            zoom = self._zooms.get(handle)
            rows = _opt_variables(original, variables, zoom)
            ops = [] if operands is None else _opt_operands(original, operands, zoom)
            _refuse_heavy_rows(ops)
            ops, patterns = _spot_patterns(ops)
            # A ramp says this once, from its own dry run.
            if self._watch_ramp is not None:
                patterns = []
            merit = _opt_default_merit(default_merit, zoom)
            if operands is None and merit is None:
                raise refuse(
                    Refusal.BAD_INPUT,
                    "give operands, default_merit, or both: the merit needs rows "
                    "to minimize and neither was given.",
                    fix="add at least one operand or ask for the default merit",
                )
            if not isinstance(dry_run, bool):
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"dry_run must be true or false, got {dry_run!r}.",
                )
            asked = _opt_floors_arg(floors)
            steps = _layout_int("maxiter", maxiter, *_MAX_ITER_RANGE)
            seconds = _number("max_seconds", max_seconds)
            if not _MAX_SECONDS_RANGE[0] <= seconds <= _MAX_SECONDS_RANGE[1]:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"max_seconds must be from {_MAX_SECONDS_RANGE[0]} to "
                    f"{_MAX_SECONDS_RANGE[1]}, got {max_seconds}.",
                )
            outside = design_verify.scope_refusal(original, rim=self._rims.get(handle))
            if outside is not None:
                raise refuse(
                    Refusal.UNSUPPORTED_SYSTEM,
                    f"{outside}. verify_lens cannot check this lens, so its result "
                    "could not be kept.",
                )
            if zoom is not None:
                return self._optimize_zoom(
                    handle,
                    original,
                    zoom,
                    rows,
                    ops,
                    merit,
                    floors=asked,
                    dry_run=dry_run,
                    maxiter=steps,
                    max_seconds=seconds,
                    patterns=patterns,
                    arguments=arguments,
                )
            # Judged once, on the lens under the handle; a ramp's preflight is
            # this call, and its steps (trial lenses) are not judged.
            folded = None
            if self._watch_ramp is None:
                folded = fold_note(original)
                # floors read global z, these rows and the default merit x and y
                if folded is not None and (
                    asked is not None
                    or merit is not None
                    or any(op["name"] in _GLOBAL_AXIS_OPERANDS for op in ops)
                ):
                    raise refuse(Refusal.UNSUPPORTED_SYSTEM, folded, fix=FOLD_FIX)
            # Floors the caller gives run lightly first, then firmly.
            staged = (
                isinstance(asked, dict)
                and merit is not None
                and not self._full_floors
                and self._watch_ramp is None
            )
            light = firm = None
            if staged:
                light = _CAPPED_WEIGHT_FACTORS[merit["kind"]] * merit["weight"]
                firm = _FLOOR_WEIGHT_FACTOR * light
            build = self._build_optimize(
                original,
                rows,
                ops,
                merit,
                asked,
                patterns=patterns,
                weight=firm if dry_run else light,
                judge_start=staged and not dry_run,
            )
            lens, problem = build.lens, build.problem
            applied, added = build.applied, build.added
            stale, start_notes = build.stale, build.start_notes
            if dry_run:
                # A dry run builds everything, reports the gates, and stores
                # nothing: the optimizer is never reached.
                gates = _opt_gates(problem, lens)
                with _fail_as("the dry run could not read the lens back"):
                    dry_readback = _state(original)
                    dry_stop_warns = _stop_warnings(original)
                failing = next(
                    (g["gate"] for g in gates if g["status"] == "fail"), None
                )
                return {
                    "handle": handle,
                    "ready": failing is None,
                    "failing_gate": failing,
                    "gates": gates,
                    "floors": applied,
                    "warnings": [
                        *stale,
                        *start_notes,
                        *build.floor_warnings,
                        *dry_stop_warns,
                    ],
                    "readback": dry_readback,
                    "merit_now": _merit_now(
                        "start",
                        original,
                        None,
                        ops,
                        merit,
                        [(0, *row) for row in build.color_rows],
                    ),
                }
            _check_start(problem)
            moved = _starts_outside_bounds(problem)

            made: _Staged | None = None
            # the joined pass of two, and the answer's second_pass
            done: _Pass | None = None
            second_pass: dict[str, Any] | None = None

            def run_pass(token, observers):
                nonlocal made, done, second_pass
                seen = None if observers is None else list(observers)
                outcome, made = self._run_pass(
                    handle,
                    original,
                    build,
                    rows,
                    ops,
                    merit,
                    asked,
                    patterns,
                    maxiter=steps,
                    max_seconds=seconds,
                    moved=moved,
                    weight=firm,
                    token=token,
                    seen=seen,
                )
                budget = None
                if self._watch_ramp is None:
                    budget = _second_budget(
                        outcome,
                        len(problem.variables),
                        staged,
                        steps,
                        seconds,
                    )
                if isinstance(budget, dict):
                    second_pass = budget
                elif budget is not None:
                    done = _judge_pass(original, build, outcome, made, rows, moved)
                    if token is not None and token.cancelled:
                        done = _join(done, None, True)
                    else:
                        second = self._second_pass(
                            handle,
                            original,
                            done,
                            rows,
                            ops,
                            merit,
                            asked,
                            patterns,
                            budget=budget,
                            weights=(light, firm),
                            maxiter=steps,
                            max_seconds=seconds,
                            token=token,
                            seen=seen,
                        )
                        second_pass = _second_object(done, second)
                        done = _join(done, second)
                    outcome = done.outcome
                # no run follows: what is still owed is said now
                if seen is not None:
                    seen[-1].say_check()
                return outcome

            observe = None
            if staged:
                observe = {
                    "merit": lambda: _merit_without(problem, added),
                    "firm": (added, firm),
                }
            outcome = self._watched_run(
                handle,
                problem,
                lens,
                rows,
                merit,
                run_pass,
                observe=observe,
            )
            if done is None:
                judged = _judge_pass(original, build, outcome, made, rows, moved)
                done = _join(judged, None, False)
            outcome, lens, moved = done.outcome, done.lens, done.moved
            build = done.build
            applied, stale = build.applied, build.stale
            start_notes = build.start_notes
            # The read-back and the stop warning come from the lens that
            # will stand under the handle (the copy on a pass, the session's
            # own otherwise), taken before the handle is replaced and inside
            # the guard: a raise there is an [optic_refused] refusal and the
            # handle keeps its lens.
            stored = lens if outcome.verdict == "pass" else original
            with _fail_as("the optimization result could not be read back"):
                readback = _state(stored)
                stop_warns = _stop_warnings(stored)
            warns = [
                *stale,
                *start_notes,
                *done.warnings,
                *_air_crossed_warnings(outcome, applied),
                *(
                    _stopped_warnings(outcome, done.lost_steps)
                    if self._watch_ramp is None
                    else []
                ),
                *(
                    _no_step_warnings(outcome, moved, done.lost_steps)
                    if self._watch_ramp is None
                    else []
                ),
                *outcome.warnings,
                *stop_warns,
            ]
            if done.stages is not None:
                # the two stages can say one text each
                warns = list(dict.fromkeys(warns))
            unsound = False
            if outcome.verdict == "pass":
                self._lenses[handle] = lens
                # a ramp is checked once, after its last step
                if self._watch_ramp is None:
                    unsound = self._judge_at_rim(handle, warns, applied)
                # A ramp hands on its steps' warnings; its steps are not read.
                if self._watch_ramp is None and folded is None:
                    note = _color_growth_warning(original, lens)
                    if note is not None:
                        warns.append(note)
            # Not inside a ramp: each of its steps changes the aperture.
            if (
                outcome.verdict == "pass"
                and applied is not None
                and self._watch_ramp is None
            ):
                note = _quality_worse_warning(
                    _maybe_finite(outcome.quality_before),
                    _maybe_finite(outcome.quality_after),
                )
                if note is not None:
                    warns.append(note)
            if outcome.verdict == "pass" and self._watch_ramp is None:
                note = _focal_length_warning(original, lens, ops)
                if note is not None:
                    warns.append(note)
            aiming = original.ray_tracer.ray_aiming_config["mode"]
            answer = _optimize_answer(
                handle,
                outcome,
                applied,
                warns,
                readback,
                aiming,
                done.lost_steps,
            )
            if done.stages is not None:
                answer["stages"] = done.stages
            if unsound:
                _say_at_beam(answer)
                if second_pass is not None and second_pass["kept"]:
                    _say_at_beam(second_pass)
            answer["second_pass"] = second_pass
            answer["trail"] = None
            # the attempts inside a ramp are not saved: the ramp saves its own
            if self._watch_ramp is None and _changed_the_lens(outcome, moved):
                notes = [
                    *([] if merit is None else ["default_merit"]),
                    *([] if applied is None else ["floors"]),
                    "max_seconds",
                ]
                answer["trail"], said = self._save_run(
                    lens,
                    _optimize_record(arguments, answer),
                    rows=rows,
                    ops=ops,
                    maxiter=steps,
                    notes=notes,
                    rim=self._rims.get(handle),
                )
                warns.extend(said)
            # nobody reads it in the steps of a ramp
            if self._watch_ramp is None:
                answer["merit_now"] = _merit_now(
                    "kept" if outcome.verdict == "pass" else "restored",
                    stored,
                    None,
                    ops,
                    merit,
                    [(0, *row) for row in build.color_rows],
                )
            return answer

    def _build_optimize(
        self,
        original: Optic,
        rows: list[dict[str, Any]],
        ops: list[dict[str, Any]],
        merit: dict[str, Any] | None,
        asked: str | dict[str, float] | None,
        step: Callable[[Optic, OptimizationProblem, list[Any]], None] | None = None,
        patterns: Sequence[str] = (),
        weight: float | None = None,
        color_rows: list[tuple[float, float, float, str, float]] | None = None,
        judge_start: bool = False,
        curvature: bool = False,
        held: dict[str, float] | None = None,
    ) -> _OptimizeBuild:
        """Build the problem of one optimization of a plain lens, on a copy.

        Args:
            original: The lens under the handle; it is not changed.
            rows: The variables, as ``_opt_variables`` returns them.
            ops: The operands, as ``_spot_patterns`` returned them.
            merit: The default merit's settings, or None.
            asked: The floors, as ``_opt_floors_arg`` returns them.
            step: Called with the copy, the problem and the floor operands once
                the floors are built, before the warnings of the start and
                before batched evaluation; it may take rows off the problem.
            patterns: The ``spot_pattern`` warnings, said behind ``spot_rows``.
            weight: The weight of every floor row, or None for the usual one.
            color_rows: The lateral color rows to add, as ``color_rows`` of an
                earlier build holds them, or None to make them for this lens.
            judge_start: Judge the floors on the start lens, before the run's
                heights take the place of the heights they start at.
            curvature: Whether a radius variable is optimized as its curvature
                (see ``_add_variable``).
            held: The default floors an earlier build applied; with ``"default"``
                floors they are taken as they are, not made or capped again.

        Returns:
            The problem, its copy of the lens, its floors and the warnings of
            the start, with batched evaluation enabled and no gate run.

        Raises:
            ValueError: ``[optic_refused]`` when the lens cannot be copied or
                the problem cannot be built on it.
        """
        # Everything below works on a copy: the handle keeps the lens it had
        # until a pass, so no refusal and no discarded run can reach it.
        with _fail_as("the lens could not be copied for optimization"):
            lens = copy.deepcopy(original)
            _float_coefficients(lens)
        with _fail_as("the optimization problem could not be built"):
            problem = OptimizationProblem(batching=False)
        free_gaps: set[int] = set()
        curved_gaps: set[int] = set()
        total = len(lens.surfaces)
        for row in rows:
            if row["type"] == "thickness":
                free_gaps.add(row["surface"] % total)
            else:
                curved_gaps.add(row["surface"] % total)
            _add_variable(problem, lens, row, curvature)
        with _fail_as("the operands were refused"):
            for op in ops:
                _add_operand(problem, lens, op)
        if merit is not None:
            # Added before enable_batching, so the batch plan holds its rows.
            with _fail_as("the default merit was refused"):
                problem.add_default_merit(
                    lens,
                    kind=merit["kind"],
                    rings=merit["rings"],
                    arms=merit["arms"],
                    weight=merit["weight"],
                )
                if color_rows is None:
                    _color_rows(problem, lens, merit)
                else:
                    for row in color_rows:
                        problem.add_residual_block(
                            LateralColorBlock(lens, *row[:4], weight=row[4])
                        )
        made_rows = [
            (b.Hx, b.Hy, b.wavelength, b.axis, b.weight)
            for b in problem.residual_blocks
            if isinstance(b, LateralColorBlock)
        ]
        start_floors: tuple[list[str], float, _Short | None] | None = None
        applied: dict[str, float] | None = None
        added: list[Any] = []
        groups: list[_FloorRows] = []
        floor_warnings: list[str] = []
        stale: list[str] = []
        start_notes: list[str] = []
        left_out: str | None = None
        start_heights: list[Any] = []
        # A ramp says this once too, from its own dry run.
        if self._watch_ramp is None:
            note = _spot_rows_warning(ops, merit, total)
            if note is not None:
                start_notes.append(note)
        start_notes += patterns

        edge_floors = False
        if asked is not None:
            if asked == "default" and held is not None:
                applied = held
            elif asked == "default":
                with _fail_as(
                    "the default floors need the lens's focal length",
                    fix="give the lens power first, or pass floors yourself",
                ):
                    efl = _scalar(lens.paraxial.f2())
                if not math.isfinite(efl) or efl == 0:
                    raise refuse(
                        Refusal.OPTIC_REFUSED,
                        f"the default floors need a finite, non-zero focal "
                        f"length; this lens has f2 = {json_safe(efl)} mm.",
                        fix="give the lens power first, or pass floors yourself",
                    )
                applied = _default_floors(efl)
            else:
                applied = asked
            # The floor weight counts every quality row's weight and the default
            # merit's, so a floor still outweighs the strongest.
            weights = [op["weight"] for op in ops]
            if merit is not None:
                weights.append(merit["weight"])
            floor_weight = _FLOOR_WEIGHT_FACTOR * max(weights)
            # Capped floors only start from the lens: with a default merit
            # they are weighed like that merit, and other rows do not count.
            capped = asked == "default" and not self._full_floors
            if capped and merit is not None:
                factor = _CAPPED_WEIGHT_FACTORS[merit["kind"]]
                floor_weight = factor * merit["weight"]
            if weight is not None:
                floor_weight = weight
            # Centre floors never read the semi-apertures.
            edge_floors = not applied.keys().isdisjoint(
                ("min_edge_glass", "min_edge_air")
            )
            if edge_floors:
                why = _set_edge_heights(lens)
                if why is not None:
                    stale.append(why)
                start_heights = [s.semi_aperture for s in lens.surfaces]
            with _fail_as("the physical floors were refused"):
                added = problem.add_physical_constraints(
                    lens,
                    **applied,
                    mode="penalty",
                    weight=floor_weight,
                )
                groups = [_FloorRows(lens, added, free_gaps, curved_gaps)]
                if judge_start:
                    shortfalls: list[_Short] = []
                    notes = _floor_result_warnings(groups, shortfalls, True)
                    worst = _worst(shortfalls)
                    share = 0.0 if worst is None else worst.share
                    start_floors = notes, share, worst
                if edge_floors:
                    # before any row is read
                    _release_heights(lens)
                if capped and held is None:
                    applied = _capped_floors(groups, applied)
                # the dummy/untouched-row filter reads indices and evaluates
                # operand values on the dropped rows
                floor_warnings = _drop_dummy_floor_rows(problem, groups[0])
            # In a ramp's steps too: each reads at its own beam heights.
            left_out = _drop_unread_floor_rows(problem, lens, added)
        if step is not None:
            step(lens, problem, added)
        # A ramp says this once, from its own dry run of the start.
        if asked is not None and self._watch_ramp is None:
            note = _floor_start_warning(problem, groups, default=asked == "default")
            if note is not None:
                start_notes.append(note)
        if left_out is not None:
            start_notes.append(left_out)
        # BatchedRayEvaluator builds its plan from the user's operand
        # input values here, so it runs under the same refusal.
        with _fail_as("could not enable batched evaluation"):
            problem.enable_batching()
        return _OptimizeBuild(
            lens=lens,
            problem=problem,
            applied=applied,
            added=added,
            groups=groups,
            floor_warnings=floor_warnings,
            stale=stale,
            start_notes=start_notes,
            edge_floors=edge_floors,
            start_heights=start_heights,
            color_rows=made_rows,
            left_out=left_out,
            start_floors=start_floors,
        )

    def _make_run(
        self,
        build: _OptimizeBuild,
        maxiter: int,
        max_seconds: float,
        token: CancelToken | None,
        seen: list[_StepObserver] | None,
        *,
        later: bool = False,
        image_only: bool = False,
        check: Callable[[Any, int], bool] | None = None,
        spent: _Spent | None = None,
    ) -> OptimizeOutcome | None:
        """Make one run of ``optimize``, its variables scaled first in a second pass.

        Args:
            build: The build of the run, its start already checked.
            maxiter: The evaluations of the run, the measuring with them.
            max_seconds: Its seconds, the measuring with them.
            token: The cancel token of the call, or None.
            seen: The observers of the call's runs so far, or None without a
                window; a later run adds its own.
            later: Whether this is not the call's first run.
            image_only: Whether a later run's steps show the image part of the
                merit, not all of it.
            check: Called with the optimizer's result and the evaluations of the
                measuring; says whether no run can follow. None keeps what the
                observer says by itself.
            spent: The account of a second pass, or None in the first: the
                variables are then not scaled.

        Returns:
            The outcome, the measuring added to its counts, or None when the
            measuring left no run to make (``spent.short`` says why).
        """
        count, took = 0, 0.0
        if spent is not None:
            started = time.monotonic()
            try:
                count, stopped = scale_by_effect(build.problem, [build.lens], token)
            except Exception:
                spent.known = False
                spent.seconds += time.monotonic() - started
                raise
            took = time.monotonic() - started
            maxiter -= count
            max_seconds -= took
            short = None
            if stopped or (token is not None and token.cancelled):
                short = "cancelled"
            elif max_seconds < _MAX_SECONDS_RANGE[0]:
                short = "time_budget"
            elif maxiter < len(build.problem.variables) + 2:
                short = "max_iter"
            if short is not None:
                spent.evaluations += count
                spent.seconds += took
                spent.short = short
                return None
        watching = None
        if seen is not None:
            if later:
                merit = None
                if image_only:

                    def merit() -> float:
                        return _merit_without(build.problem, build.added)

                seen.append(seen[-1].following(build.problem, build.lens, merit))
            observer = seen[-1]
            if check is not None and observer.check:
                observer.check = lambda result: check(result, count)
            watching = [observer]
        try:
            outcome = optimize_and_verify(
                build.problem,
                build.lens,
                "dls",
                maxiter=maxiter,
                max_seconds=max_seconds,
                cancel_token=token,
                observers=watching,
                quality=lambda: _merit_without(build.problem, build.added),
            )
        except Exception:
            if spent is not None:
                spent.known = False
                spent.seconds += took
            raise
        if spent is None:
            return outcome
        used, seconds = outcome.evaluations, outcome.run_time_s
        return replace(
            outcome,
            evaluations=None if used is None else used + count,
            run_time_s=took if seconds is None else seconds + took,
        )

    def _run_pass(
        self,
        handle: str,
        original: Optic,
        build: _OptimizeBuild,
        rows: list[dict[str, Any]],
        ops: list[dict[str, Any]],
        merit: dict[str, Any] | None,
        asked: str | dict[str, float] | None,
        patterns: Sequence[str],
        *,
        maxiter: int,
        max_seconds: float,
        moved: bool,
        weight: float | None,
        token: CancelToken | None,
        seen: list[_StepObserver] | None,
        spent: _Spent | None = None,
    ) -> tuple[OptimizeOutcome | None, _Staged | None]:
        """Make the run of one pass of ``optimize``: one run, or light and firm.

        It does not open or close the window's run.

        Args:
            handle: The handle the run is for.
            original: The lens under the handle; it is not changed.
            build: The build of the pass, its start already checked.
            rows: The variables, as ``_opt_variables`` returned them.
            ops: The operands, as ``_spot_patterns`` returned them.
            merit: The default merit's settings, or None.
            asked: The floors, as ``_opt_floors_arg`` returned them.
            patterns: The ``spot_pattern`` warnings.
            maxiter: The evaluations of the pass.
            max_seconds: The optimizer's seconds of the pass.
            moved: Whether the run starts outside its bounds.
            weight: The weight of the floor rows of the firm stage, or None for
                one run. It is given only when the caller gave floors as a dict
                together with a default merit, and the build judged the start
                (``judge_start``): the stages read all three.
            token: The cancel token of the run, or None.
            seen: The observers of the call's runs so far, or None.
            spent: The account of a second pass, or None for the first pass.

        Returns:
            The outcome, and what the two stages came to, or None for one run.
            Both are None when a second pass could not start its first run.
        """
        if weight is None:
            needed = 2 * len(build.problem.variables) + 3
            check = None
            if spent is None:

                def check(result: Any, measured: int) -> bool:
                    stopped = token is not None and token.cancelled
                    return stopped or _ends_the_call(result, maxiter, needed)

            outcome = self._make_run(
                build,
                maxiter,
                max_seconds,
                token,
                seen,
                later=spent is not None,
                check=check,
                spent=spent,
            )
            return outcome, None
        made = self._run_stages(
            handle,
            original,
            build,
            rows,
            ops,
            merit,
            asked,
            patterns,
            maxiter=maxiter,
            max_seconds=max_seconds,
            moved=moved,
            weight=weight,
            token=token,
            seen=seen,
            spent=spent,
        )
        return (None, None) if made is None else (made.outcome, made)

    def _run_stages(
        self,
        handle: str,
        original: Optic,
        first: _OptimizeBuild,
        rows: list[dict[str, Any]],
        ops: list[dict[str, Any]],
        merit: dict[str, Any],
        asked: dict[str, float],
        patterns: Sequence[str],
        *,
        maxiter: int,
        max_seconds: float,
        moved: bool,
        weight: float,
        token: CancelToken | None,
        seen: list[_StepObserver] | None,
        spent: _Spent | None = None,
    ) -> _Staged | None:
        """Run the floors lightly, then firmly, and choose the lens that stands.

        Only the light stage can refuse the call; what goes wrong later leaves
        the firm stage out and keeps what the light one won.

        Args:
            handle: The handle the run is for.
            original: The lens under the handle; it is not changed.
            first: The build of the light stage, its start already checked and
                its floors judged.
            rows: The variables, as ``_opt_variables`` returned them.
            ops: The operands, as ``_spot_patterns`` returned them.
            merit: The default merit's settings.
            asked: The floors the caller gave.
            patterns: The ``spot_pattern`` warnings.
            maxiter: The evaluations of the pass.
            max_seconds: The optimizer's seconds of the pass.
            moved: Whether the light stage starts outside its bounds.
            weight: The weight of the floor rows of the firm stage.
            token: The cancel token of the run, or None.
            seen: The observers of the call's runs so far, or None.
            spent: The account of a second pass, or None for the first pass.

        Returns:
            What the stages came to, or None when a second pass could not start
            its light stage.
        """

        def cancelled() -> bool:
            return token is not None and token.cancelled

        variables = len(first.problem.variables)
        # for one stage of a second pass: the measuring, and one step
        needed = 2 * variables + 3
        started = time.monotonic()
        decided: list[tuple[int, float] | None] = []
        share = max(1, int(_LIGHT_SHARE * maxiter))

        def left_out_after(result: Any, measured: int) -> bool:
            # "check" at the end of the light stage only when no stage follows:
            # the firm stage's budget is decided here, once, for both
            used = getattr(result, "n_evals", None)
            if not isinstance(used, numbers.Integral) or isinstance(used, bool):
                used = None
            since = seen[0].started
            spent_s = time.monotonic() - (started if since is None else since)
            decided.append(_firm_budget(maxiter, max_seconds, used, spent_s, variables))
            return cancelled() or decided[0] is None

        def too_few_after(result: Any, measured: int) -> bool:
            # a second pass: the time of a run is known only from its outcome
            return cancelled() or _too_few_left(result, maxiter - measured, needed)

        if spent is not None:
            share = min(share, maxiter - needed)
        light = self._make_run(
            first,
            share,
            _LIGHT_SHARE * max_seconds,
            token,
            seen,
            later=spent is not None,
            image_only=True,
            check=left_out_after if spent is None else too_few_after,
            spent=spent,
        )
        if light is None:
            return None
        judged = {}
        if light.verdict == "pass":
            judged["light"] = _judge_floors(first, light)
        second: _OptimizeBuild | None = None
        firm: OptimizeOutcome | None = None
        outside = False
        left_out: str | None = None
        if decided:
            budget = decided[0]
        else:  # a second pass, no observer, or its end was not reached
            budget = _firm_budget(
                maxiter,
                max_seconds,
                light.evaluations,
                light.run_time_s,
                variables,
                None if spent is None else needed,
            )
        if light.stop_reason == "cancelled" or cancelled():
            left_out = "stopped"
        elif light.verdict == "refused":
            # out of scope, which no variable can change
            left_out = "the lens cannot be checked"
        elif budget is None:
            left_out = "no budget left"
        else:
            try:
                second = self._build_optimize(
                    first.lens if light.verdict == "pass" else original,
                    rows,
                    ops,
                    merit,
                    asked,
                    patterns=patterns,
                    weight=weight,
                    color_rows=first.color_rows,
                    curvature=spent is not None,
                )
                _check_start(second.problem)
                outside = _starts_outside_bounds(second.problem)
                check = None
                if spent is None:
                    used = light.evaluations

                    def check(result: Any, measured: int) -> bool:
                        return (
                            cancelled()
                            or used is None
                            or _ends_the_call(result, maxiter - used, 2 * needed)
                        )

                if cancelled():
                    left_out = "stopped"
                else:
                    firm = self._make_run(
                        second,
                        *budget,
                        token,
                        seen,
                        later=True,
                        image_only=True,
                        check=check,
                        spent=spent,
                    )
                    if firm is None:
                        short = spent.short
                        left_out = (
                            "stopped" if short == "cancelled" else "no budget left"
                        )
                    elif firm.verdict == "pass":
                        judged["firm"] = _judge_floors(second, firm)
            except Exception as exc:  # noqa: BLE001 - the light stage has run
                text = str(exc)
                if not _is_refusal_text(text):
                    text = f"{type(exc).__name__}: {text}"
                left_out = "stopped" if cancelled() else f"it cannot start: {text}"
        return _choose(
            first,
            light,
            second,
            firm,
            left_out,
            (moved, outside),
            cancelled(),
            judged,
        )

    def _second_pass(
        self,
        handle: str,
        original: Optic,
        first: _Pass,
        rows: list[dict[str, Any]],
        ops: list[dict[str, Any]],
        merit: dict[str, Any] | None,
        asked: str | dict[str, float] | None,
        patterns: Sequence[str],
        *,
        budget: tuple[int, float],
        weights: tuple[float | None, float | None],
        maxiter: int,
        max_seconds: float,
        token: CancelToken | None,
        seen: list[_StepObserver] | None,
    ) -> _Second:
        """Optimize once more from the lens that stands, radii as curvatures.

        It never raises: a lens the first pass kept is not lost.

        Args:
            handle: The handle the call is for.
            original: The lens under the handle; it is not changed.
            first: The first pass, judged.
            rows: The variables, as ``_opt_variables`` returned them.
            ops: The operands, as ``_spot_patterns`` returned them.
            merit: The default merit's settings, or None.
            asked: The floors, as ``_opt_floors_arg`` returned them.
            patterns: The ``spot_pattern`` warnings.
            budget: The evaluations and seconds the first pass left.
            weights: The floor weight of the first run, and that of the firm
                stage, or None for one run.
            maxiter: The evaluations of the whole call.
            max_seconds: The optimizer's seconds of the whole call.
            token: The cancel token of the call, or None.
            seen: The observers of the call's runs so far, or None.

        Returns:
            What the pass came to.
        """
        given = isinstance(asked, dict)
        kept = first.outcome.verdict == "pass"
        light, firm = weights
        spent = _Spent()
        try:
            start = first.lens if kept else original
            build = self._build_optimize(
                start,
                rows,
                ops,
                merit,
                asked,
                patterns=patterns,
                weight=light,
                color_rows=first.build.color_rows,
                judge_start=firm is not None,
                curvature=True,
                held=first.build.applied if asked == "default" else None,
            )
            _check_start(build.problem)
            moved = _starts_outside_bounds(build.problem)
            outcome, made = self._run_pass(
                handle,
                start,
                build,
                rows,
                ops,
                merit,
                asked,
                patterns,
                maxiter=budget[0],
                max_seconds=budget[1],
                moved=moved,
                weight=firm,
                token=token,
                seen=seen,
                spent=spent,
            )
            done = None
            if outcome is not None:
                done = _judge_pass(
                    start, build, outcome, made, rows, moved, curvature=True
                )
        except Exception as exc:  # noqa: BLE001 - the first pass has its lens
            text = str(exc)
            if not _is_refusal_text(text):
                text = f"{type(exc).__name__}: {text}"
            return _Second(
                done=None,
                evaluations=None,
                seconds=spent.seconds or None,
                stop_reason=None,
                why=f"it could not start: {text}",
                given=given,
            )
        if done is None:
            stop_reason, seconds = spent.short, spent.seconds
            evaluations = spent.evaluations
            if stop_reason == "cancelled":
                why = "stopped"
            else:
                why = _with_advice(
                    "the budget ended while the variables were measured",
                    _second_advice(kept, stop_reason, maxiter, max_seconds),
                )
        else:
            stop_reason, why = done.outcome.stop_reason, ""
            evaluations = done.outcome.evaluations
            if evaluations is not None:
                evaluations += spent.evaluations
            seconds = done.outcome.run_time_s
            if spent.seconds:
                seconds = spent.seconds + (seconds or 0.0)
        return _Second(
            done=done,
            evaluations=evaluations if spent.known else None,
            seconds=seconds,
            stop_reason=stop_reason,
            why=why,
            given=given,
        )

    def _watched_run(
        self,
        handle: str,
        problem: OptimizationProblem,
        lens: Optic,
        rows: list[dict[str, Any]],
        default_merit: dict[str, Any] | None,
        run: Callable[[CancelToken | None, list[_StepObserver] | None], Any],
        zoom: tuple[Zoom, list[Optic]] | None = None,
        observe: dict[str, Any] | None = None,
    ) -> OptimizeOutcome:
        """Make the run of ``optimize``, watchable by a person.

        The run reports its own failures as an outcome (the restore is internal
        to design/optimize.py); the guard here covers the start merit it reads
        there before its own try, so no uncoded exception can leave the tool.

        The token of the run is armed only now, once every argument and the
        start check have been accepted, so a refusal before it is a ``call``
        event and nothing else; the ``run`` events open and close the body,
        whether or not it raised. A step of someone else's
        ramp runs under that ramp's token, and reports its steps under the
        caller's own handle, never under the ramp's trial key.

        Args:
            handle: The handle the run is for.
            problem: The problem of the run.
            lens: The lens whose snapshot a step carries: the run's copy, on a
                zoom position 0.
            rows: The caller's variables, for the ``setup`` event.
            default_merit: The default merit's settings, for ``setup``.
            run: Called with the cancel token and the observers; returns the
                outcome.
            zoom: On a zoom, its table and the lenses of its positions.
            observe: More arguments of the run's ``_StepObserver``.

        Returns:
            What ``run`` returned.
        """
        ramp = self._watch_ramp
        token: CancelToken | None = None
        watch_handle = handle
        reason: str | None = None
        if ramp is not None:
            token, watch_handle = ramp
        elif self._watch_owner:
            token = _new_cancel_token()
        observers: list[_StepObserver] | None = None
        if token is not None:
            observers = [
                _StepObserver(
                    self._watch,
                    problem,
                    lens,
                    watch_handle,
                    zoom=zoom,
                    check=ramp is None,
                    **(observe or {}),
                )
            ]
        if ramp is None and token is not None:
            self._watch_run_lens(handle, "optimize")
            # armed last: nothing can fail between here and the try
            self._watch.arm(token)
        outcome = None
        try:
            if ramp is None and token is not None:
                # Opened inside the try, so the finally below always closes
                # what it opened: a run start that cannot go out must not
                # leave the link armed against a run that has ended.
                self._watch_run("optimize", "start", None)
            if observers is not None:
                # what the window's Optimization panel is to show
                self._publish_quietly(
                    lambda: observers[0].publish_setup(rows, default_merit)
                )
            with _fail_as("the optimization run was refused"):
                outcome = run(token, observers)
            reason = outcome.stop_reason
        finally:
            if ramp is None and token is not None:
                self._watch.disarm()
                final = kept = None
                if outcome is not None:
                    final = _maybe_finite(outcome.merit_after)
                    kept = outcome.verdict == "pass"
                self._watch_run("optimize", "end", reason, final, kept)
        return outcome

    def _optimize_zoom(
        self,
        handle: str,
        original: Optic,
        zoom: Zoom,
        rows: list[dict[str, Any]],
        ops: list[dict[str, Any]],
        merit: dict[str, Any] | None,
        *,
        floors: Any,
        dry_run: bool,
        maxiter: int,
        max_seconds: float,
        patterns: Sequence[str] = (),
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Optimize all positions of a zoom in one problem.

        Every position has a lens of its own. A shared variable is one on
        position 0 and a pickup from it on every other position; a moving gap is
        one variable per position. Each position has a ``total_track`` operand of
        weight 0, so that its lens belongs to the problem and is updated with it.
        A kept run is stored as the zoom built from those lenses.

        Args:
            handle: The handle of the zoom.
            original: The lens under the handle. It is not changed.
            zoom: Its table.
            rows: The variables, as ``_opt_variables`` returned them.
            ops: The operands, as ``_spot_patterns`` returned them.
            merit: The default merit, as ``_opt_default_merit`` returned it.
            floors: What ``_opt_floors_arg`` returned; ``min_edge_air`` is not
                taken.
            dry_run: Report the gates and the positions; no run, nothing stored.
            maxiter: The budget of residual evaluations.
            max_seconds: The wall-clock budget in seconds.
            patterns: The ``spot_pattern`` warnings of the rows.
            arguments: The call as given, for the file of a kept run.

        Returns:
            The answer of ``optimize`` for a zoom, or of its dry run.

        Raises:
            ValueError: ``[out_of_range]``, ``[unsupported_system]`` and
                ``[optic_refused]``, as ``optimize`` says.
        """
        count = len(zoom.names)
        made_variables = sum(
            len(_variable_places(r["type"], r["surface"], r["position"], zoom))
            for r in rows
        )
        made_operands = sum(count if op["position"] is None else 1 for op in ops)
        for what, given, made, limit in (
            ("variables", len(rows), made_variables, _MAX_OPT_VARIABLES),
            ("operands", len(ops), made_operands, _MAX_OPT_OPERANDS),
        ):
            if made > limit:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"{given} {what} over {count} positions make {made}, more than "
                    f"{limit}.",
                )
        if isinstance(floors, dict) and "min_edge_air" in floors:
            raise refuse(
                Refusal.UNSUPPORTED_SYSTEM,
                "min_edge_air does not work on a zoom yet.",
                fix="leave it out and give min_center_air; the run is kept only when "
                "verify_lens finds no touching elements",
            )
        if len(original.pickups) or original.solves.solves:
            raise refuse(
                Refusal.UNSUPPORTED_SYSTEM,
                "optimize of a zoom sets links of its own, and this lens has a "
                "pickup or a solve.",
                fix="use a lens without pickups and solves",
            )
        note = fold_note(original)
        if note is not None:
            raise refuse(Refusal.UNSUPPORTED_SYSTEM, note, fix=FOLD_FIX)

        with _fail_as("the lens could not be copied for optimization"):
            base = copy.deepcopy(original)
            _float_coefficients(base)
        with _zoom_errors():
            views = [position_lens(base, zoom, i) for i in range(count)]
        with _fail_as("the optimization problem could not be built"):
            problem = OptimizationProblem(batching=False)
        for row in rows:
            places = _variable_places(
                row["type"], row["surface"], row["position"], zoom
            )
            for place in places:
                _add_variable(problem, views[place or 0], row)
            if places == [None]:
                with _fail_as("a shared variable could not be linked"):
                    for view in views[1:]:
                        view.pickups.add(
                            row["surface"],
                            _link_path(row),
                            row["surface"],
                            source_optic=views[0],
                        )
        with _fail_as("the operands were refused"):
            for index, view in enumerate(views):
                # keeps the position up to date in the run; it adds no merit
                problem.add_operand(
                    operand_type="total_track",
                    target=0.0,
                    weight=0,
                    input_data={"optic": view},
                )
                for op in ops:
                    if op["position"] in (None, index):
                        _add_operand(problem, view, op)
        if merit is not None:
            with _fail_as("the default merit was refused"):
                for view, share in zip(views, merit["position_weights"], strict=True):
                    problem.add_default_merit(
                        view,
                        kind=merit["kind"],
                        rings=merit["rings"],
                        arms=merit["arms"],
                        weight=merit["weight"] * share,
                    )
                    _color_rows(
                        problem, view, {**merit, "weight": merit["weight"] * share}
                    )
        colors = [
            (
                next(i for i, view in enumerate(views) if view is b.optic),
                b.Hx,
                b.Hy,
                b.wavelength,
                b.axis,
                b.weight,
            )
            for b in problem.residual_blocks
            if isinstance(b, LateralColorBlock)
        ]
        applied: dict[str, float] | None = None
        groups: list[_FloorRows] = []
        added: list[Any] = []
        floor_warnings: list[str] = []
        stale: list[str] = []
        start_notes: list[str] = []
        note = _spot_rows_warning(ops, merit, len(original.surfaces))
        if note is not None:
            start_notes.append(note)
        start_notes += patterns
        edge_floors = False
        if floors is not None:
            applied = (
                self._zoom_default_floors(views, zoom)
                if floors == "default"
                else floors
            )
            if merit is None:
                weight = _FLOOR_WEIGHT_FACTOR * max(op["weight"] for op in ops)
            else:
                weight = _CAPPED_WEIGHT_FACTORS[merit["kind"]] * merit["weight"]
            edge_floors = "min_edge_glass" in applied
            if edge_floors:
                stale = self._set_floor_heights(handle, views[0], zoom.names[0])
                start_heights = [s.semi_aperture for s in views[0].surfaces]
            with _fail_as("the physical floors were refused"):
                groups = _zoom_floor_groups(problem, views, zoom, rows, applied, weight)
                if edge_floors:
                    # before any row is read
                    _release_heights(views[0])
                added = [op for group in groups for op in group.added]
                if floors == "default":
                    applied = _capped_floors(groups, applied)
                for group in groups:
                    floor_warnings += _drop_dummy_floor_rows(problem, group)
            left_out = _drop_unread_floor_rows(problem, views[0], groups[0].added)
            note = _floor_start_warning(problem, groups, default=floors == "default")
            start_notes += [text for text in (note, left_out) if text is not None]
        with _fail_as("could not enable batched evaluation"):
            problem.enable_batching()
        if dry_run:
            # read before the gates, which move the lenses
            readings = _position_readings(problem, views, zoom.surfaces)
            gates = _opt_gates(problem, views[0], views, zoom.names, zoom.surfaces)
            with _fail_as("the dry run could not read the lens back"):
                readback = _state(original)
                stop_warns = _stop_warnings(original)
            failing = next((g["gate"] for g in gates if g["status"] == "fail"), None)
            return {
                "handle": handle,
                "ready": failing is None,
                "failing_gate": failing,
                "gates": gates,
                "floors": applied,
                "warnings": [*stale, *start_notes, *floor_warnings, *stop_warns],
                "readback": readback,
                "positions": [
                    {
                        "index": index,
                        "name": name,
                        **{f"{key}_before": value for key, value in reading.items()},
                    }
                    for index, (name, reading) in enumerate(
                        zip(zoom.names, readings, strict=True)
                    )
                ],
                "merit_now": _merit_now("start", original, zoom, ops, merit, colors),
            }
        _check_start(problem)
        moved = _starts_outside_bounds(problem)
        before = _position_readings(problem, views, zoom.surfaces)
        after: list[dict[str, Any]] = []
        built: list[tuple[Optic, Zoom, list[dict[str, Any]], list[str]]] = []

        def after_run() -> str | None:
            after.extend(_position_readings(problem, views, zoom.surfaces))
            for surface in zoom.surfaces:
                gaps = [row["gaps"][str(surface)] for row in after]
                if None not in gaps and max(gaps) - min(gaps) <= _EQUAL_GAP_TOL:
                    return (
                        f"the result is no zoom: the gap after surface {surface} "
                        "ended equal at every position"
                    )
            first = views[0]
            if edge_floors:
                # the zoom to be stored carries none of the heights of the run;
                # _make_zoom derives its own
                first = copy.deepcopy(first)
                for surface in first.surfaces:
                    surface.semi_aperture = None
            try:
                built.append(
                    _make_zoom(
                        first,
                        [
                            {"name": name, "gaps": row["gaps"]}
                            for name, row in zip(zoom.names, after, strict=True)
                        ],
                    )
                )
            except ValueError as exc:
                return f"the result is no zoom: {exc}"
            return None

        outcome = self._watched_run(
            handle,
            problem,
            views[0],
            rows,
            merit,
            lambda token, observers: optimize_and_verify(
                problem,
                views[0],
                "dls",
                maxiter=maxiter,
                max_seconds=max_seconds,
                cancel_token=token,
                observers=observers,
                quality=lambda: _merit_without(problem, added),
                positions=dict(zip(zoom.names, views, strict=True)),
                after_run=after_run,
            ),
            zoom=(zoom, views),
        )
        # A run without a step that kept the start's merit: each position keeps
        # its own, so that they still add up to the answer's. Read again, they
        # can differ in the last digits.
        if (
            outcome.iterations == 0
            and outcome.merit_after == outcome.merit_before
            and (not moved or outcome.stopped_at_start)
        ):
            for end, start in zip(after, before, strict=False):  # after may be empty
                end["merit"] = start["merit"]
        kept = outcome.verdict == "pass"
        if applied is not None:
            if outcome.restore_incomplete:
                floor_warnings.append(
                    "floor_check_failed: the floors of the lens under the handle "
                    "were not checked (restore incomplete)"
                )
            else:
                if edge_floors:
                    # a kept run is judged at the sizes of its check, else at the
                    # floor heights of the start: the run may have replaced them
                    sizes = outcome.sizes or {}
                    for k in range(1, len(views[0].surfaces) - 1):
                        height = sizes.get(k, start_heights[k])
                        views[0].surfaces[k].set_semi_aperture(height)
                floor_warnings = _floor_result_warnings(
                    groups, None, outcome.verdict != "pass"
                )
        if kept:
            lens, table, _, made = built[0]
            _clear_flat_conics(lens, rows)
        with _fail_as("the optimization result could not be read back"):
            stored = lens if kept else original
            readback = _state(stored)
            stored_warns = made if kept else _stop_warnings(stored)
        color = focal = None
        if kept:
            self._lenses[handle] = lens
            self._zooms[handle] = table
            color, focal = _zoom_change_warnings((original, zoom), (lens, table), ops)
        warns = [
            _ZOOM_RUN_WARNING if applied is None else _ZOOM_FLOORS_WARNING,
            *stale,
            *start_notes,
            *floor_warnings,
            *_stopped_warnings(outcome),
            *_no_step_warnings(outcome, moved),
            *outcome.warnings,
            *stored_warns,
        ]
        quality = None
        if kept and applied is not None:
            quality = _quality_worse_warning(
                _maybe_finite(outcome.quality_before),
                _maybe_finite(outcome.quality_after),
            )
        unsound = kept and self._judge_at_rim(handle, warns, applied)
        warns += [note for note in (color, quality, focal) if note is not None]
        aiming = original.ray_tracer.ray_aiming_config["mode"]
        answer = _optimize_answer(handle, outcome, applied, warns, readback, aiming)
        if unsound:
            _say_at_beam(answer)
        answer["positions"] = [
            {
                "index": index,
                "name": name,
                **{
                    f"{key}_{when}": reading[index][key] if reading else None
                    for key in ("efl", "merit", "gaps")
                    for when, reading in (("before", before), ("after", after))
                },
            }
            for index, name in enumerate(zoom.names)
        ]
        answer["second_pass"] = None
        answer["trail"] = None
        if _changed_the_lens(outcome, moved):
            answer["trail"], said = self._save_run(
                lens,
                _optimize_record(arguments, answer),
                rows=rows,
                ops=ops,
                maxiter=maxiter,
                notes=["zoom"],
                zoom=table,
                rim=self._rims.get(handle),
            )
            warns.extend(said)
        answer["merit_now"] = _merit_now(
            "kept" if kept else "restored",
            stored,
            table if kept else zoom,
            ops,
            merit,
            colors,
        )
        return answer

    def ramp_aperture(
        self,
        handle: str,
        target: float,
        variables: list[dict[str, Any]],
        operands: list[dict[str, Any]] | None = None,
        default_merit: dict[str, Any] | None = None,
        floors: str | dict[str, float | None] | None = "default",
        step: float | None = None,
        min_step: float | None = None,
        max_steps: int = 20,
        max_seconds: float = 120,
        maxiter: int = 1000,
    ) -> dict[str, Any]:
        """Step the lens's aperture toward a target, optimizing at each step.

        A lens that optimizes well at one aperture often cannot be optimized
        straight to a much larger one, so this tool walks there. It moves the
        lens's own aperture value toward ``target`` in steps, calls optimize on
        a private copy at each value, and keeps the last step whose run
        verified. A step that does not verify halves the step; once the halved
        step falls under ``min_step`` the ramp stops at the aperture it could
        reach, which it reports as ``ceiling``. The lens under ``handle`` is
        replaced once, at the end, by the design of the last accepted step; a
        ramp that accepts nothing leaves the lens exactly as it was. With a
        mounting rim (set_system) the kept lens is then checked at the rim, once:
        when it fails there, a ``rim`` warning stands first in ``warnings``.

        A ramp that accepted an aperture is saved, unasked, as one file,
        ``trail/<NNN>.json`` under the root: the lens it kept with the call and
        its steps. load_lens reads it, the window opens it (File > Open), and
        ``optivibe_run.arguments`` in it are those of this call. No tool deletes
        these files.

        Everything but the aperture value goes to optimize unchanged, so its
        refusals and its gates stay its own. Before the first step
        the tool runs a dry run on the session lens: a gate that already fails
        at the start aperture stops the ramp before anything is tried. The dry
        run and every step share ``max_seconds``. A folded lens is refused as
        optimize refuses it, judged at the start only.

        A person watching in the GUI can press STOP; the ramp then stops with
        stop_reason ``cancelled`` and keeps the last step that verified. The
        attempt under way ends at the optimizer's next evaluation, and the check
        of its lens follows, which takes some seconds. An aperture at which no
        step was made is not kept: its row is ``rejected``. There is no
        ``run_stopped`` warning on a ramp. Do not restart a cancelled ramp unless
        the person asks. One STOP ends the whole ramp, not just the optimize call
        it lands in: the ramp holds one token for all of its steps, publishes
        one ``run`` pair of events for the ramp as a whole, and reports every
        step under ``handle``, never under its own private trial key.

        Args:
            handle: A handle returned by load_lens or new_lens.
            target: The aperture value to walk to, greater than 0, and below 1
                for objectNA. The direction comes from the target alone, so an
                imageFNO ramp moves the same way as an EPD one: a smaller F/# is a
                larger aperture, as a larger objectNA is.
            variables: Passed to optimize: its 1 to 60 variable dicts.
            operands: Passed to optimize: its operand dicts, or null when
                ``default_merit`` carries the merit; their weights are limited
                as there.
            default_merit: Passed to optimize: null, or its default-merit dict.
            floors: Passed to optimize: ``"default"``, null, or a floors dict.
                ``"default"``: the full shares, heavily weighted; they are not
                lowered to fit the lens.
            step: The aperture change one attempt tries. Null takes a quarter
                of the distance to the target; otherwise greater than 0. A step
                is never larger than the distance left to go, and it halves on
                every step that does not verify.
            min_step: The smallest step worth trying. Null takes a sixteenth of
                ``step``; otherwise greater than 0 and at most ``step``.
            max_steps: The most optimize attempts the ramp may make, 1 to 50.
            max_seconds: The wall-clock budget for the whole ramp, 1 to 600.
                One attempt is never given more than 300 of it, optimize's own
                cap, and the first attempt always runs. The budget is read
                between attempts, so a long run can still outlast it.
            maxiter: Passed to optimize as its budget of residual evaluations.

        Returns:
            ``handle``, ``aperture_type`` (the lens's own), ``start_value``,
            ``target``, ``final_value`` (the aperture of the lens now under the
            handle), ``reached_target``, ``stop_reason`` (``target``,
            ``cancelled``, ``ceiling``, ``max_steps`` or ``time_budget``),
            ``ceiling`` (the
            value of the attempt that ended the ramp at ``ceiling``, else
            null), ``steps`` (one row per attempt: ``value``, ``outcome`` —
            accepted, rejected or refused — ``merit_before``, ``merit_after``,
            ``iterations``, ``stop_reason`` and ``why``; on a refused attempt
            ``merit_before``, ``merit_after``, ``iterations`` and
            ``stop_reason`` are null and ``why`` holds the refusal text),
            ``run_time_s``, ``warnings`` (an optional ``rim`` first, then
            ``spot_rows`` and ``floor_start`` of the starting lens, also when no
            step was accepted, with ``spot_pattern`` between them when given;
            then the warnings of the last accepted attempt's run; then
            ``lateral_color``, when
            the ramp made the chief ray's colors spread further apart at the image;
            last ``focal_length``, when the ramp moved the focal length with no f1
            or f2 row to set it) and ``readback`` (the surfaces re-read from the lens
            the handle now holds), and ``trail``, the ramp's file
            ("trail/007.json") or null; a ``trail_not_saved`` warning says when
            it could not be written.

        Raises:
            ValueError: ``[unknown_handle]``; ``[unsupported_system]`` for a
                lens optimize cannot read as a system, for a lens set as
                telecentric in object space with another aperture than objectNA or
                fields by angle, for an aperture type
                other than EPD, imageFNO, objectNA or paraxialImageFNO, and for
                an objectNA lens without an object surface or with fewer than two
                surfaces, with its object distance not above 0, its object at
                infinity or not in air, or with an NA that is not above 0 and below 1;
                ``[no_effect]`` when the aperture already holds ``target``;
                ``[bad_input]`` and ``[out_of_range]`` for the ramp arguments
                and, unchanged, for whatever optimize refuses in
                ``variables``, ``operands``, ``default_merit``, ``floors`` or
                ``maxiter``; ``[optic_refused]`` for a radius variable on a
                surface that is flat or has |radius| of 1e6 mm or more at the
                start, for an aperture value that cannot be ramped, when the
                preflight dry run reports a failing gate, and when a trial lens
                cannot be prepared. What optimize
                itself refuses with ``[optic_refused]`` mid-ramp is not a
                refusal here: it is one refused step, the step halves and the
                ramp goes on.
        """
        with self._exclusive():
            # as given, for the file of the ramp
            arguments = {
                "target": target,
                "variables": variables,
                "operands": operands,
                "default_merit": default_merit,
                "floors": floors,
                "step": step,
                "min_step": min_step,
                "max_steps": max_steps,
                "max_seconds": max_seconds,
                "maxiter": maxiter,
            }
            original = self._get(handle)
            _require_drawable_system(original)
            telecentric = design_verify.telecentric_problems(original)
            if telecentric:
                raise refuse(Refusal.UNSUPPORTED_SYSTEM, f"{telecentric[0]}.")
            ap_type = original.aperture.ap_type
            if ap_type not in _RAMPABLE_APERTURE_TYPES:
                raise refuse(
                    Refusal.UNSUPPORTED_SYSTEM,
                    f"the aperture type {ap_type!r} has no value a ramp can "
                    "step; it needs EPD, imageFNO or objectNA.",
                    fix="set an EPD, imageFNO or objectNA aperture with set_system "
                    "first",
                )
            with _fail_as("the lens's aperture could not be read"):
                start = _scalar(original.aperture.value)
            if ap_type == "objectNA":
                _require_na_scope(original, start)
            if not math.isfinite(start) or start <= 0:
                raise refuse(
                    Refusal.OPTIC_REFUSED,
                    f"the lens's aperture value {json_safe(start)} cannot be ramped.",
                    fix="set a finite aperture with set_system",
                )
            goal = _number("target", target, positive=True)
            if ap_type == "objectNA" and goal >= 1:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"an objectNA target must be below 1, got {goal:g}.",
                )
            if abs(goal - start) <= _RAMP_TOL * max(1.0, abs(start)):
                raise refuse(
                    Refusal.NO_EFFECT,
                    f"the aperture already holds {json_safe(start)}, which is "
                    "where the ramp would walk to.",
                )
            if step is None:
                size = abs(goal - start) / 4
            else:
                size = _number("step", step, positive=True)
            if min_step is None:
                # A subnormal step halves to 0.0, and nothing is ever below a
                # floor of 0.0, so the floor is at least the smallest normal
                # float.
                smallest = max(size / 16, sys.float_info.min)
            else:
                smallest = _number("min_step", min_step)
                if not 0 < smallest <= size:
                    raise refuse(
                        Refusal.OUT_OF_RANGE,
                        f"min_step must be greater than 0 and at most step "
                        f"({size}), got {smallest}.",
                    )
            cap = _layout_int("max_steps", max_steps, *_MAX_RAMP_STEPS_RANGE)
            seconds = _number("max_seconds", max_seconds)
            if not _MAX_RAMP_SECONDS_RANGE[0] <= seconds <= _MAX_RAMP_SECONDS_RANGE[1]:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"max_seconds must be from {_MAX_RAMP_SECONDS_RANGE[0]} to "
                    f"{_MAX_RAMP_SECONDS_RANGE[1]}, got {max_seconds}.",
                )
            direction = 1 if goal > start else -1
            current = start
            attempts = 0
            moved = False
            ceiling: float | None = None
            stop_reason: str | None = None
            steps: list[dict[str, Any]] = []
            warns: list[Any] = []
            kept_floors: dict[str, float] | None = None
            # "default" floors stay full and heavy for the dry run and each step.
            self._full_floors = True
            try:
                # The clock starts before the dry run: max_seconds budgets both.
                # Every call here is by keyword, so the ramp cannot be mixed up
                # by an optimize argument reorder.
                t0 = _ramp_clock()
                # The arguments and the preflight
                # dry run come before there is a token at all, so a refusal there
                # is a ``call`` event and nothing else. The dry run is
                # unconditional: a STOP that arrived early cannot talk the ramp out
                # of the one check that tells it the ramp could not have started.
                start_notes = self._ramp_preflight(
                    handle,
                    variables,
                    operands,
                    floors,
                    maxiter,
                    seconds,
                    default_merit,
                )
                # Against the lens at the start: a surface a step made nearly
                # flat would be refused at the end.
                file_rows = _opt_variables(original, variables)
                file_ops, _ = _spot_patterns(
                    [] if operands is None else _opt_operands(original, operands)
                )
                token = _new_cancel_token()
                # The copy comes after the clock and the dry run: what the preflight
                # refuses costs no copy, and its time counts against max_seconds.
                with _fail_as("the ramp could not copy the lens"):
                    accepted = copy.deepcopy(original)
                if token.cancelled:
                    # Nothing was tried and no run was opened: the ramp reports the
                    # STOP and leaves the lens exactly as it was.
                    stop_reason = "cancelled"
                else:
                    # One token and one run for the whole ramp:
                    # a STOP that lands inside one attempt ends the ramp, and
                    # every step is reported under the caller's own handle, never
                    # under the ramp's private trial key.
                    self._watch_run_lens(handle, "ramp_aperture")
                    self._watch.arm(token)
                    self._watch_ramp = (token, handle)
                try:
                    if self._watch_ramp is not None:
                        # Opened inside the try, so the finally below always closes
                        # what it opened: a run start that cannot go out must not
                        # leave the ramp's one token armed under a stale key.
                        self._watch_run("ramp_aperture", "start", None)
                    while not stop_reason and current != goal and attempts < cap:
                        if token.cancelled:
                            # the check before each step
                            stop_reason = "cancelled"
                            break
                        remaining = seconds - (_ramp_clock() - t0)
                        if attempts and remaining < 1:
                            stop_reason = "time_budget"
                            break
                        # The first attempt runs whatever the clock says, and never
                        # with less than the 1 second optimize itself demands.
                        attempt_seconds = min(remaining, _RAMP_ATTEMPT_CAP)
                        if not attempts:
                            attempt_seconds = max(1, attempt_seconds)
                        # A step is never larger than the distance left to go, so a
                        # failed last step bisects the gap rather than being retried.
                        size = min(size, abs(goal - current))
                        nxt = current + direction * size
                        past = (nxt - goal) * direction > 0
                        if past or abs(nxt - goal) <= _RAMP_TOL * max(1.0, abs(goal)):
                            nxt = goal
                        # Prepared outside the per-attempt guard: a copy or an
                        # aperture Optiland will not take aborts the whole ramp.
                        with _fail_as("the trial lens could not be prepared"):
                            trial = copy.deepcopy(accepted)
                            trial.set_aperture(ap_type, nxt)
                        # set_aperture leaves the normalization of the aperture
                        # before; a step of no iteration would be checked with it
                        said: list[str] = []
                        _update_paraxial(trial, said)
                        attempts += 1
                        self._lenses[_RAMP_KEY] = trial
                        self._set_rim(_RAMP_KEY, self._rims.get(handle))
                        refusal: str | None = None
                        outcome: dict[str, Any] | None = None
                        try:
                            try:
                                outcome = self.optimize(
                                    handle=_RAMP_KEY,
                                    variables=variables,
                                    operands=operands,
                                    floors=floors,
                                    maxiter=maxiter,
                                    max_seconds=attempt_seconds,
                                    default_merit=default_merit,
                                )
                            except ValueError as exc:
                                if not str(exc).startswith(_RAMP_REFUSAL_PREFIX):
                                    raise
                                refusal = str(exc)
                        finally:
                            # The lens optimize left under the key is the accepted
                            # design on a pass; the key never outlives the attempt.
                            stored = self._lenses.pop(_RAMP_KEY, None)
                            self._rims.pop(_RAMP_KEY, None)
                        if refusal is not None:
                            verified = False
                            steps.append(
                                {
                                    "value": _maybe_finite(nxt),
                                    "outcome": "refused",
                                    "merit_before": None,
                                    "merit_after": None,
                                    "iterations": None,
                                    "stop_reason": None,
                                    "why": refusal,
                                }
                            )
                        else:
                            why = outcome["why"]
                            verified = outcome["verdict"] == "pass"
                            # Stopped before a step: nothing was optimized at this
                            # aperture, though the lens may verify at it.
                            if (
                                verified
                                and outcome["stop_reason"] == "cancelled"
                                and not outcome["iterations"]
                            ):
                                verified = False
                                why = "stopped with no step accepted at this aperture"
                            steps.append(
                                {
                                    "value": _maybe_finite(nxt),
                                    "outcome": "accepted" if verified else "rejected",
                                    "merit_before": _maybe_finite(
                                        outcome["merit_before"]
                                    ),
                                    "merit_after": _maybe_finite(
                                        outcome["merit_after"]
                                    ),
                                    # optimize's own int (or None): _maybe_finite
                                    # would turn 12 into 12.0; a count stays an int.
                                    "iterations": outcome["iterations"],
                                    "stop_reason": outcome["stop_reason"],
                                    "why": why,
                                }
                            )
                            if verified:
                                accepted = stored
                                current = nxt
                                warns = [*said, *outcome["warnings"]]
                                kept_floors = outcome["floors"]
                                moved = True
                        # The stop reasons in this order: the
                        # target, then the STOP the person watching pressed, then a
                        # step too small to try again, then the cap, and the budget
                        # before the next attempt (checked above).
                        if current == goal:
                            stop_reason = "target"
                            break
                        if token.cancelled:
                            stop_reason = "cancelled"
                            break
                        if not verified:
                            size /= 2
                            if size < smallest:
                                stop_reason = "ceiling"
                                ceiling = nxt
                                break
                        if attempts >= cap:
                            stop_reason = "max_steps"
                            break
                finally:
                    if self._watch_ramp is not None:
                        self._watch_ramp = None
                        self._watch.disarm()
                        self._watch_run("ramp_aperture", "end", stop_reason)
                run_time = _maybe_finite(_ramp_clock() - t0)
                if moved:
                    # set_aperture cleared the heights, and a step without edge
                    # floors sets none
                    _store_heights(accepted)
                with _fail_as("the ramp result could not be read back"):
                    readback = _state(accepted if moved else original)
                warns = [*start_notes, *warns]
                if moved:
                    self._lenses[handle] = accepted
                    self._judge_at_rim(handle, warns, kept_floors)
                    # once for the whole walk; the steps say nothing
                    # No color spread on a fold. The preflight has refused a folded
                    # lens with floors or a default merit, so only rows alone ask.
                    if (
                        default_merit is not None
                        or floors is not None
                        or fold_note(original) is None
                    ):
                        note = _color_growth_warning(original, accepted)
                        if note is not None:
                            warns.append(note)
                    note = _focal_length_warning(original, accepted, operands)
                    if note is not None:
                        warns.append(note)
                answer = {
                    "handle": handle,
                    "aperture_type": ap_type,
                    "start_value": _maybe_finite(start),
                    "target": _maybe_finite(goal),
                    "final_value": _maybe_finite(current),
                    "reached_target": stop_reason == "target",
                    "stop_reason": stop_reason,
                    "ceiling": None if ceiling is None else _maybe_finite(ceiling),
                    "steps": steps,
                    "run_time_s": run_time,
                    "warnings": warns,
                    "readback": readback,
                    "trail": None,
                }
                if moved:
                    notes = [
                        *([] if default_merit is None else ["default_merit"]),
                        *([] if floors is None else ["floors"]),
                        "max_seconds",
                        "ramp",
                    ]
                    keys = (
                        "stop_reason",
                        "run_time_s",
                        "warnings",
                        "aperture_type",
                        "start_value",
                        "final_value",
                        "reached_target",
                        "ceiling",
                        "steps",
                    )
                    record = {
                        "tool": "ramp_aperture",
                        "arguments": arguments,
                        **{key: answer[key] for key in keys},
                    }
                    answer["trail"], said = self._save_run(
                        accepted,
                        record,
                        rows=file_rows,
                        ops=file_ops,
                        maxiter=maxiter,
                        notes=notes,
                        rim=self._rims.get(handle),
                    )
                    warns.extend(said)
                return answer
            finally:
                self._full_floors = False

    def _ramp_preflight(
        self,
        handle: str,
        variables: list[dict[str, Any]],
        operands: list[dict[str, Any]] | None,
        floors: str | dict[str, float | None] | None,
        maxiter: int,
        seconds: float,
        default_merit: dict[str, Any] | None,
    ) -> list[str]:
        """Run the dry run every ramp starts with, or refuse what it fails.

        A gate that already fails at the start aperture means the ramp cannot
        get going, so nothing is stepped and the person watching is spared a
        walk that would only lose ground. Every argument goes to ``optimize``
        by keyword, so the ramp cannot be mixed up by an argument reorder.

        Args:
            handle: The handle the ramp is walking.
            variables: Passed to optimize unchanged.
            operands: Passed to optimize unchanged.
            floors: Passed to optimize unchanged.
            maxiter: Passed to optimize unchanged.
            seconds: The ramp's whole budget; the dry run is given no more of
                it than one attempt may have.
            default_merit: Passed to optimize unchanged.

        Returns:
            The starting lens's ``spot_rows`` and ``floor_start`` warnings, in the
            order of the dry run, or an empty list.
        """
        dry = self.optimize(
            handle=handle,
            variables=variables,
            operands=operands,
            floors=floors,
            maxiter=maxiter,
            max_seconds=min(seconds, _RAMP_ATTEMPT_CAP),
            default_merit=default_merit,
            dry_run=True,
        )
        if dry["ready"]:
            said_once = ("floor_start:", "spot_rows:", "spot_pattern:")
            return [w for w in dry["warnings"] if w.startswith(said_once)]
        failing = dry["failing_gate"]
        detail = None
        for row in dry["gates"]:
            if row["gate"] == failing:
                detail = row["detail"]
                break
        raise refuse(
            Refusal.OPTIC_REFUSED,
            f"the ramp cannot start: gate {failing}: {detail}",
            fix="run optimize with dry_run=True and fix what the failing gate names",
        )

    def save_candidate(
        self,
        handle: str,
        name: str,
        label: str | None = None,
        criteria_path: str | None = None,
        parent_seq: int | None = None,
    ) -> dict[str, Any]:
        """Keep a numbered copy of the lens with its verdicts beside the bytes.

        The candidate is written exactly as ``save_lens`` writes — Optiland's
        own JSON writer into a temp file, then ``os.replace`` — as
        ``candidates/<name>_<NNN>.json``, or ``candidates/<name>_<NNN>_<label>.json``
        when a label is given, at the next free seq of this ``name``. The
        verdicts are this session's own: ``verify_lens`` always, ``grade`` when
        ``criteria_path`` is given, and they are recorded beside the bytes they
        were earned by in ``candidates/<name>.manifest.json``, which is the
        only source of truth for the seq numbers and the verdicts. A candidate's
        file name is derived from the manifest's row and from nothing else. The
        session lens is never changed.

        Args:
            handle: A handle returned by load_lens or new_lens.
            name: The design the candidate belongs to: 1 to 64 lowercase
                letters, digits, '_' or '-', starting with a lowercase letter or
                digit, and not a stem Windows reserves (con, prn, aux, nul,
                com1-com9, lpt1-lpt9). Each name has its own seq counter, its
                own manifest and its own keeper.
            label: Optional word for the file name: 1 to 32 lowercase letters,
                digits or '-', starting with a lowercase letter or digit. It
                carries no underscore, so the file name parses back.
            criteria_path: A ``.json`` criteria file under the server's root,
                graded as the candidate is saved; its verdict is recorded and
                later gates ``promote_best``.
            parent_seq: The seq of the candidate this one was derived from. It
                must be a candidate of this ``name``.

        Returns:
            ``name``, ``seq``, ``sha256`` (the hash of the bytes as written),
            ``label``, ``parent_seq``, ``path`` and ``manifest`` (root-relative
            POSIX paths), ``verify`` (``verdict`` and ``why``), ``grade``
            (``verdict``, ``why`` and the ``warnings`` of ``grade``, or null)
            and ``index_advanced`` (true when a seq was skipped because
            something already stood at its file name).

        Raises:
            ValueError: ``[bad_input]`` for a ``name``, ``label``,
                ``parent_seq`` or ``criteria_path`` of the wrong kind;
                ``[out_of_range]`` for a ``parent_seq`` below 1; ``[not_found]``
                for a ``parent_seq`` that is not a candidate of ``name``;
                ``[optic_refused]`` for a manifest that cannot be read or does
                not hold the manifest schema; ``[symlink]``, ``[is_directory]``,
                ``[not_found]`` and ``[write_failed]`` for what blocks the
                store; and whatever ``verify_lens`` and ``grade`` refuse. A
                refusal leaves nothing written: the folder is made only after
                every check has passed.
        """
        with self._exclusive():
            lens = self._get(handle)
            name = _store_name(name)
            label = _store_label(label)
            parent_seq = _store_parent_seq(parent_seq)
            verify = self.verify_lens(handle)
            graded = None
            grade_row = None
            result_grade = None
            if criteria_path is not None:
                graded = self.grade(handle, criteria_path)
                # The criteria file is looked up here, beside the grade that
                # read it: every read that can refuse belongs before the first
                # write, so no candidate can stand without its row.
                grade_row = self._grade_record(graded, criteria_path)
                result_grade = {
                    "verdict": graded["verdict"],
                    "why": graded["why"],
                    "warnings": graded["warnings"],
                }
            rows, _ = self._read_manifest(name)
            seqs = [row["seq"] for row in rows]
            if parent_seq is not None and parent_seq not in seqs:
                raise refuse(
                    Refusal.NOT_FOUND,
                    f"parent_seq {parent_seq} is not a candidate of '{name}'",
                    fix="name the seq of a candidate of this name, or leave "
                    "parent_seq out",
                )
            self._ensure_store_dir(_STORE_DIR)
            seq = 1 if not seqs else max(seqs) + 1
            index_advanced = False
            while True:
                filename = _candidate_filename(name, seq, label)
                if not os.path.lexists(self.root / _STORE_DIR / filename):
                    break
                seq += 1
                index_advanced = True
            candidate_rel = f"{_STORE_DIR}/{filename}"
            manifest_rel = f"{_STORE_DIR}/{_manifest_filename(name)}"
            candidate_fix = _store_fix(candidate_rel)
            manifest_fix = _store_fix(manifest_rel)
            candidate_target = self._resolve_write(
                candidate_rel,
                False,
                suffix=".json",
                fix=candidate_fix,
            )
            manifest_target = self._resolve_write(
                manifest_rel,
                True,
                suffix=".json",
                fix=manifest_fix,
            )
            # The bytes are hashed while they still stand in the temp file, so
            # the manifest records the hash of exactly what was put in place.
            temp: str | None = None
            try:
                folder = candidate_target.parent
                fd, temp = tempfile.mkstemp(dir=folder, suffix=".tmp")
                os.close(fd)
                save_optiland_file(_written(lens, self._rims.get(handle)), temp)
                sha256 = hashlib.sha256(Path(temp).read_bytes()).hexdigest()
                os.replace(temp, candidate_target)
                temp = None
            except Exception as exc:
                raise refuse(
                    Refusal.WRITE_FAILED,
                    f"Could not write the candidate '{candidate_rel}': {exc}",
                    fix=candidate_fix,
                ) from exc
            finally:
                if temp is not None:
                    with contextlib.suppress(OSError):
                        os.remove(temp)
            verdict = {"verdict": verify["verdict"], "why": verify["why"]}
            row = {
                "seq": seq,
                "label": label,
                "parent_seq": parent_seq,
                "sha256": sha256,
                "verify": verdict,
                "grade": grade_row,
                "promoted": None,
            }
            rows.append(row)
            try:
                self._write_store_bytes(
                    manifest_target,
                    manifest_rel,
                    _manifest_bytes(name, rows, manifest_rel),
                    fix=manifest_fix,
                )
            except Exception as exc:
                # The manifest is the truth about the seq numbers, so a store
                # with a candidate no manifest mentions is the failure to
                # undo, not the one to leave behind. A coded refusal
                # travels on unchanged; anything else — a bare ValueError
                # included — is wrapped as the same [write_failed] the
                # writers give, so no uncoded text can leave the tool.
                with contextlib.suppress(OSError):
                    os.remove(candidate_target)
                if isinstance(exc, ValueError) and _is_refusal_text(str(exc)):
                    raise
                raise refuse(
                    Refusal.WRITE_FAILED,
                    f"Could not write '{manifest_rel}': {exc}",
                    fix=manifest_fix,
                ) from exc
            return {
                "name": name,
                "seq": seq,
                "path": candidate_rel,
                "sha256": sha256,
                "label": label,
                "parent_seq": parent_seq,
                "verify": verdict,
                "grade": result_grade,
                "index_advanced": index_advanced,
                "manifest": manifest_rel,
            }

    def promote_best(
        self,
        name: str,
        seq: int,
        force: bool = False,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Copy a passing candidate to the design's keeper, ``BEST_<name>.json``.

        The gate is the verdict recorded when the candidate was saved: the
        row's ``verify`` must be ``pass`` and its ``grade``, when it has one,
        too. A row that does not pass is promoted only with ``force=True`` and
        a ``reason``, which is kept in the manifest beside the bytes; a
        candidate whose file no longer hashes to what the manifest recorded is
        refused whatever ``force`` says, because then the verdict on
        the row is not a verdict about these bytes. The keeper is a byte copy
        of the candidate file — never of the lens in the session — written as
        ``save_lens`` writes, and the manifest is written first, so a keeper
        never stands without its record.

        Args:
            name: The design, as ``save_candidate`` takes it.
            seq: The candidate's seq: a whole number of 1 or more.
            force: Promote even a row that does not pass. Needs a ``reason``.
            reason: Why a failing candidate is acceptable; it is stripped, and
                a blank one counts as none. With ``force`` false it is only a
                note kept beside the promotion.

        Returns:
            ``name``, ``seq``, ``sha256`` (of the bytes copied), ``best_path``
            (the root-relative POSIX path of the keeper), ``forced`` (true only
            when a failing row was overridden), ``reason`` (stripped, or null),
            ``verify`` and ``grade`` as the row records them, and ``replaced``
            (whether a keeper stood there before).

        Raises:
            ValueError: ``[bad_input]`` for a ``name``, ``seq``, ``force`` or
                ``reason`` of the wrong kind, or ``force`` without a reason;
                ``[out_of_range]`` for a ``seq`` below 1; ``[not_found]`` for a
                seq with no row, or a row whose file is gone;
                ``[optic_refused]`` for a manifest that cannot be read, a
                candidate that changed on disk, and a failing row that was not
                forced; ``[symlink]``, ``[is_directory]`` and ``[write_failed]``
                for what blocks the store. Nothing is written before the gate
                and the re-hash have passed.
        """
        with self._exclusive():
            name = _store_name(name)
            seq = _store_seq(seq)
            if not isinstance(force, bool):
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"force must be true or false, got {force!r}.",
                )
            if reason is not None and not _is_str(reason):
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"reason must be a string or null, got {reason!r}.",
                )
            note = None if reason is None else reason.strip()
            if not note:
                # A reason of spaces only is no reason at all: nothing is
                # stored, and force over it is refused below.
                note = None
            if force and not note:
                raise refuse(
                    Refusal.BAD_INPUT,
                    "force needs a reason: say why this candidate is acceptable",
                    fix="pass force=True together with a reason that says what "
                    "makes the failing candidate acceptable",
                )
            rows, previous = self._read_manifest(name)
            row = next((item for item in rows if item["seq"] == seq), None)
            if row is None or previous is None:
                raise refuse(
                    Refusal.NOT_FOUND,
                    f"'{name}' has no candidate with seq {seq}.",
                    fix="save the lens with save_candidate, then promote the "
                    "seq it reports",
                )
            filename = _candidate_filename(name, seq, row["label"])
            candidate_rel = f"{_STORE_DIR}/{filename}"
            data = self._read_store_file(filename)
            if data is None:
                raise refuse(
                    Refusal.NOT_FOUND,
                    f"the candidate file '{candidate_rel}' is missing.",
                    fix="save the lens again with save_candidate",
                )
            old = row["sha256"]
            sha256 = hashlib.sha256(data).hexdigest()
            if sha256 != old:
                raise refuse(
                    Refusal.OPTIC_REFUSED,
                    f"candidate {name} seq {seq} changed on disk since it was "
                    f"saved (sha256 {old} -> {sha256})",
                    fix="save the lens again with save_candidate",
                )
            promotable = self._is_promotable(row)
            if not promotable and not force:
                raise refuse(
                    Refusal.OPTIC_REFUSED,
                    self._not_promotable(name, seq, row),
                    fix="fix the lens and save a new candidate, or pass "
                    "force=true with a reason",
                )
            forced = bool(force and not promotable)
            best_rel = _best_filename(name)
            manifest_rel = f"{_STORE_DIR}/{_manifest_filename(name)}"
            best_fix = _store_fix(best_rel)
            manifest_fix = _store_fix(manifest_rel)
            # Both write paths are settled before either is written, so a
            # blocked keeper cannot leave a manifest that records a promotion
            # nothing was kept of.
            best_target = self._resolve_write(
                best_rel,
                True,
                suffix=".json",
                fix=best_fix,
            )
            manifest_target = self._resolve_write(
                manifest_rel,
                True,
                suffix=".json",
                fix=manifest_fix,
            )
            replaced = os.path.lexists(best_target)
            row["promoted"] = {"forced": forced, "reason": note}
            self._write_store_bytes(
                manifest_target,
                manifest_rel,
                _manifest_bytes(name, rows, manifest_rel),
                fix=manifest_fix,
            )
            try:
                self._replace_bytes(best_target, data)
            except Exception as exc:
                # The guard above read this row out of those bytes, so the
                # manifest stands on disk and its bytes are in hand: the
                # restore always has something to put back.
                back = self._restore_manifest(manifest_target, previous)
                said = "The manifest was put back as it was."
                if not back:
                    said = "The manifest could NOT be put back."
                raise refuse(
                    Refusal.WRITE_FAILED,
                    f"Could not write the keeper '{best_rel}': {exc}. {said}",
                    fix=best_fix,
                ) from exc
            grade = row["grade"]
            result_grade = None
            if grade is not None:
                result_grade = {"verdict": grade["verdict"], "why": grade["why"]}
            return {
                "name": name,
                "seq": seq,
                "best_path": best_rel,
                "sha256": sha256,
                "forced": forced,
                "reason": note,
                "verify": dict(row["verify"]),
                "grade": result_grade,
                "replaced": replaced,
            }

    def find_glasses(
        self,
        name: str | None = None,
        catalog: str | None = None,
        nd_min: float | None = None,
        nd_max: float | None = None,
        vd_min: float | None = None,
        vd_max: float | None = None,
        partner_of: str | list[str] | None = None,
        min_delta_vd: float | None = None,
        max_delta_pgf: float | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Look glasses up by name, search them by nd/vd range, or rank partners.

        Read-only over Optiland's own ``GlassTable``: the shared frame is
        loaded and read, never modified. Three modes. ``name`` returns every
        row of that glass, narrowed by ``catalog``. With ``nd_min``,
        ``nd_max``, ``vd_min``, ``vd_max`` and/or a ``catalog`` it searches
        inclusively; a value the table lacks never passes a bound on its
        column. ``partner_of`` (a name or [name, catalog]) ranks every other
        glass as an achromat partner of the reference by ``|delta_pgf| /
        |delta_vd|`` ascending, then larger ``|delta_vd|``, then name,
        catalog and row order; the reference itself is excluded by position,
        and the top-level ``catalog`` narrows candidates only — it never
        picks the reference. Names and catalogs match case-insensitively. A
        missing value is ``null`` with provenance ``missing``, never ``0``;
        nd, vd, pgf and dpgf each carry their provenance. Partner candidates
        without a finite vd or pgf are dropped and counted in
        ``excluded_missing`` after the narrowing; ``min_delta_vd`` (default
        10) and ``max_delta_pgf`` bound the ranking; ``limit`` (1 to 200,
        default 20) truncates after the full ranking.

        Args:
            name: A glass name, for name mode. Not with a bound or partner_of.
            catalog: A catalog narrowing the name, the search or the
                candidates, never the partner_of reference.
            nd_min: Lowest nd accepted, inclusive.
            nd_max: Highest nd accepted, inclusive.
            vd_min: Lowest vd accepted, inclusive.
            vd_max: Highest vd accepted, inclusive.
            partner_of: The reference glass, as a name or [name, catalog].
            min_delta_vd: Smallest |delta_vd| worth ranking. Default 10.
            max_delta_pgf: Largest |delta_pgf| worth ranking; 0 allows only
                an exact match. Omit for no cap.
            limit: At most this many rows are returned, 1 to 200. Default 20.

        Returns:
            ``mode`` (``"name"``, ``"search"`` or ``"partner"``),
            ``total_matches`` (kept rows before ``limit``), ``truncated``,
            ``reference`` and ``excluded_missing`` (set in partner mode only,
            ``None`` otherwise), and ``rows``, each with name, catalog, nd,
            vd, pgf, dpgf, the two lambda bounds in um and a provenance per
            value; partner rows add the signed ``delta_vd``, ``delta_pgf``
            and ``figure``.

        Raises:
            ValueError: ``[bad_input]`` for an argument of the wrong kind or
                a mix of modes; ``[out_of_range]`` for a non-finite number,
                an inverted bound, a ``limit`` outside 1 to 200, a
                ``min_delta_vd`` not above 0 or a negative ``max_delta_pgf``;
                ``[unknown_name]`` for a catalog the table has none of;
                ``[unknown_material]`` for a glass the table has none of, or
                one the named catalog does not hold; ``[ambiguous_name]`` for
                a bare ``partner_of`` name held by two or more catalogs;
                ``[missing_data]`` when the reference glass has no finite
                vd or pgf.
        """
        with self._exclusive():
            return glasses.find(
                GlassTable.load(),
                name=name,
                catalog=catalog,
                nd_min=nd_min,
                nd_max=nd_max,
                vd_min=vd_min,
                vd_max=vd_max,
                partner_of=partner_of,
                min_delta_vd=min_delta_vd,
                max_delta_pgf=max_delta_pgf,
                limit=limit,
            )

    def starting_points(
        self,
        fno: float,
        hfov: float,
        efl: float,
        n: int = 4,
        n_elements: int | list[int] | None = None,
        max_ttl: float | None = None,
        min_bfd: float | None = None,
        catalogs: list[str] | None = None,
        effort: str = "standard",
        seed: int = 1,
    ) -> dict[str, Any]:
        """Generate lenses for a first-order request, to be optimized.

        They are starting points, not designs. Every returned lens is stored;
        fewer than ``n`` may come back. They are spherical and refractive, for
        an object at infinity and F-d-C light, within f/0.95 to 16, a half
        field of 2 to 80 deg and 1 to 18 elements. The same seed gives the same
        lenses; change it for other ones. ``max_ttl`` and ``min_bfd`` can be
        missed: then ``constraint_violated`` is in ``flags``. ``metrics`` are
        the generator's own (its rays, F-d-C, its pupil; ``rms_wfe_waves`` is
        of all colors): use them to compare candidates with each other, and
        measure with evaluate. The order is the generator's. A stop that stands
        free in air is stored flat, as an iris is, before verify_lens judges the
        lens; metrics and order are from before that. Some lenses come with
        vignetting factors at some fields: spot and verdict are then of the cut
        pupil, and a ``vignetting_factors`` warning names field and factor. Set
        the brief's wavelengths and fields with set_system before optimizing, then
        verify again. A call usually takes 10 to 60 s, longer when little fits.
        It cannot be stopped: STOP does nothing; after Esc it runs on, other
        calls wait, and nothing is kept. The first use downloads about 35 MB of
        model files from Hugging Face into the user's cache, outside --root.

        Args:
            fno: The f-number.
            hfov: HALF the full field of view, in degrees: 14.4 for a full field
                of 28.8.
            efl: The focal length in mm.
            n: How many candidates to ask for, 1 to 8. Default 4.
            n_elements: The element count, or [min, max], in 1 to 18; a cemented
                doublet counts 2.
            max_ttl: The longest total track wanted, in mm.
            min_bfd: The shortest back focal distance wanted, in mm.
            catalogs: Glass catalog names of Optiland, such as ["schott"], or
                null for any.
            effort: "standard", the longer polish, or "fast", quicker and
                rougher.
            seed: 0 to 2**31 - 1. Default 1.

        Returns:
            ``handle``: the first candidate that passes verify_lens, not
            necessarily rank 1, or null when none does; all are then still
            there with their verdicts and reasons, since a start that fails at
            an edge can be repaired, and the first warning says so.
            ``request``: what was asked, ``hfov`` and ``seed`` included, and
            ``full_field_deg``, twice ``hfov``.
            ``candidates``, each with ``rank``, ``handle``, ``verdict``,
            ``why``, ``warnings``, ``n_elements``, ``glasses``, ``metrics``
            (a value that is not finite is null) and ``flags`` (the ones that
            are true). ``warnings``: the generator's.

        Raises:
            ValueError: ``[bad_input]``, ``[out_of_range]`` or
                ``[unknown_name]`` for an argument; ``[not_installed]``,
                ``[no_design]``, ``[missing_data]`` or ``[optic_refused]`` when
                the generator fails; ``[cancelled]``, with nothing kept.
        """
        with self._exclusive():
            token = CALL_TOKEN.get()
            points, said = _generate_starts(
                _start_request(
                    fno,
                    hfov,
                    efl,
                    n,
                    n_elements,
                    max_ttl,
                    min_bfd,
                    catalogs,
                    effort,
                    seed,
                )
            )
            stored: list[str] = []
            try:
                candidates = []
                for point in points:
                    _refuse_cancelled(token)
                    _flatten_iris(point.optic)
                    point.optic.ray_tracer.set_aiming("robust")
                    handle = self._store(point.optic)["handle"]
                    stored.append(handle)
                    try:
                        report = self.verify_lens(handle)
                    except ValueError as exc:
                        report = {
                            "verdict": "refused",
                            "why": str(exc),
                            "warnings": vignetting_warnings(point.optic),
                        }
                    candidates.append(_start_candidate(point, handle, report))
                passed = next(
                    (c["handle"] for c in candidates if c["verdict"] == "pass"), None
                )
                if passed is None:
                    said.insert(
                        0,
                        "no_passing_start: no candidate passes verify_lens. All are "
                        "stored with their verdicts and reasons; a start that fails "
                        "at an edge can be repaired.",
                    )
                result = {
                    "handle": passed,
                    "request": _start_asked(points.specs),
                    "candidates": candidates,
                    "warnings": said,
                }
                _refuse_cancelled(token)
            except BaseException as exc:
                for handle in stored:
                    del self._lenses[handle]
                ours = isinstance(exc, ValueError) and _is_refusal_text(str(exc))
                if isinstance(exc, Exception) and not ours:
                    raise _start_broke(exc) from exc
                raise
            return result

    def get_viewer_lens(self) -> dict[str, Any]:
        """Take the lens the person has in the watch window, as a new handle.

        Call it first when the person interrupted you (Esc), pressed STOP, or
        says they changed the lens. No existing handle changes, and the window
        is left as it is.

        Returns:
            ``handle`` (always new), ``num_surfaces`` and ``readback`` as
            new_lens gives them; ``source``: "edited" (the person's version;
            go on with this handle) or "unchanged" (the lens the window was
            last sent, or its empty start-up lens); ``kept_left``: how many
            other edited versions the window still holds, each handed over by
            another call. While it is above 0, tell the person and ask which
            version they want. ``warnings`` (empty when there is nothing to
            say): a ``loose_glass`` warning names a surface whose glass name is
            not exact, and the glass Optiland took for it. ``zoom``, when the
            window holds a table of positions: the table, as describe_lens
            gives it, and the new handle is a zoom of it, with the warnings
            set_zoom would give. A ``zoom_not_taken`` warning says that the
            handle has no positions: the window's table was refused (``zoom``
            is that table, and nothing of it is lost), or the window gave none
            while the session holds a zoom lens.
            A lens with pickups or solves is taken without them, its values
            unchanged: a ``links_fixed`` warning names them.
            A ``glass_range`` warning names a glass used at a wavelength outside
            its data. A ``vignetting_factors`` warning names the fields whose
            factors change the pupil. A ``rim_not_taken`` warning says that the
            window knows no mounting rim, when a lens of this session has one.

        Raises:
            ValueError: ``[no_viewer]`` no window is open on this root, or the
                link was lost while waiting; ``[viewer_no_answer]`` no reply in
                5 s (an older or frozen viewer); ``[viewer_busy]`` a dialog is
                open or the window's own optimizer is running;
                ``[viewer_failed]`` the window's lens could not be taken;
                ``[cancelled]`` the call was cancelled, and nothing was taken.
        """
        with self._exclusive():
            token = CALL_TOKEN.get()
            status, number, reply = self._watch.request(
                {"what": "lens"}, VIEWER_REPLY_TIMEOUT, token
            )
            # Nobody will hear a cancelled call: take nothing, so the edit
            # stays the person's and the next pull offers it again.
            _refuse_cancelled(token)
            if status == "lost":
                raise refuse(Refusal.NO_VIEWER, "no viewer window is linked.")
            if status == "timeout":
                raise refuse(
                    Refusal.VIEWER_NO_ANSWER,
                    f"the viewer did not answer in {VIEWER_REPLY_TIMEOUT:g} s.",
                )
            lens, texts, stated = self._viewer_lens(reply)
            table = _viewer_table(reply.get("zoom"), lens, stated)
            zoom, said, refused = None, [], None
            if table is not None:
                positions = [{"name": r["name"], "gaps": r["gaps"]} for r in table]
                try:
                    lens, zoom, _, said = _make_zoom(lens, positions)
                except Exception as exc:  # noqa: BLE001 - the lens is taken anyway
                    refused = str(exc)
                    if not isinstance(exc, ValueError):
                        refused = f"{type(exc).__name__}: {exc}"
            result = self._store(lens)
            result["source"] = reply["source"]
            result["kept_left"] = reply["kept_left"]
            result["warnings"] = [*_loose_glass_warnings(lens), *said]
            if texts:
                kept = "The window keeps its links."
                if zoom is not None:
                    kept = (
                        "The window keeps its links; the other positions here "
                        "differ from the first in the gaps of the table only."
                    )
                fixed = _links_fixed(texts, "the window", kept)
                result["warnings"].insert(0, fixed)
            if zoom is not None:
                self._zooms[result["handle"]] = zoom
                result["zoom"] = zoom_table(lens, zoom)
            elif refused is not None:
                result["zoom"] = table
                name = table[0]["name"].strip()[:_ZOOM_NAME_LENGTH]
                result["warnings"].append(
                    f"zoom_not_taken: this handle is configuration {name} alone, "
                    f"because the window's table was refused ({refused[:200]}). The "
                    "table is in zoom: tell the user, and give its names and gaps "
                    "to set_zoom once the reason is gone."
                )
            elif self._zooms:
                result["warnings"].append(
                    "zoom_not_taken: this handle is a plain lens without positions. "
                    "The window shows one position of a zoom at most; the zooms of "
                    f"this session ({', '.join(self._zooms)}) are unchanged. If this "
                    "lens came from one of them, set its positions again with "
                    "set_zoom. Tell the user."
                )
            result["warnings"] += glass_range_warnings(lens)
            result["warnings"] += vignetting_warnings(lens)
            if self._rims:
                result["warnings"].append(
                    "rim_not_taken: this handle has no mounting rim, the window knows "
                    "none. The lenses of this session with one are unchanged "
                    f"({', '.join(self._rims)}). If this lens came from one of them, "
                    "give the rim again with set_system. Tell the user."
                )
            try:
                _refuse_cancelled(token)  # cancelled while it was being stored
            except ValueError:
                del self._lenses[result["handle"]]
                self._zooms.pop(result["handle"], None)
                raise
            # a viewer that connects later is greeted with this one
            self._publish_quietly(
                lambda: self._watch_lens(
                    result["handle"], "get_viewer_lens", self._watch.keep
                )
            )
            # only now that the handle is stored: this confirms the hand-over
            self._watch.publish({"event": "taken", "id": number})
            return result

    def open_viewer(self) -> dict[str, Any]:
        """Open the watch window on this session's root, for the person.

        Call it when the person asks to see the lens or the window; a design
        needs no window. The window shows the lens of the last call that
        changed one, and follows the later ones. No tool closes it.

        Returns:
            ``connected``: true when a window is linked and answers, or is
            busy. ``started``: true when this call started a window. With
            ``connected`` false the window is still starting: it is linked at a
            later call.

        Raises:
            ValueError: ``[viewer_failed]`` the GUI extra is not installed, the
                window could not be started, or it closed at once;
                ``[cancelled]`` the call was cancelled, and a window already
                started stays.
        """
        with self._exclusive():
            token = CALL_TOKEN.get()
            # read before any dial: a window of another session clears it too
            process = self._viewer_process
            connected = started = False
            try:
                self._watch.retry()
                self._watch.poll()
                connected = self._viewer_answers(token)
                if not connected:
                    needed = ("optiland_gui", "PySide6")
                    if any(importlib.util.find_spec(name) is None for name in needed):
                        raise refuse(
                            Refusal.VIEWER_FAILED,
                            "the window needs the GUI extra, which is not installed.",
                            fix="ask the person to install this server with its "
                            '"gui" extra, or go on without the window',
                        )
                    _refuse_cancelled(token)
                    if process is None or process.poll() is not None:
                        process, started = self._start_viewer(), True
                    connected = self._await_viewer(process, token)
            finally:
                # waited for until a window answers or the child has ended
                alive = process is not None and process.poll() is None
                self._viewer_process = process if alive and not connected else None
                if not self._watch.connected:
                    self._watch.retry()  # the next tool call dials again
            return {"connected": connected, "started": started}

    def _viewer_answers(self, token: CancelToken | None) -> bool:
        """Whether a window is linked and takes a request.

        A window of another session accepts the link and drops it, so an open
        socket alone says nothing. A busy window that does not reply in time
        counts. The reply's lens is not used and not confirmed as taken.

        Raises:
            ValueError: ``[cancelled]`` when the call was cancelled while
                asking.
        """
        status, _, _ = self._watch.request(
            {"what": "lens"}, VIEWER_REPLY_TIMEOUT, token
        )
        if status == "cancelled":
            _refuse_cancelled(token)
        return status in ("reply", "timeout")

    def _viewer_command(self) -> list[str]:
        """The command that opens the watch window on this root.

        ``-P`` keeps the current folder out of the import path: it can be the
        root, and a ``.py`` file there is not to be run.
        """
        module = "optivibe_optiland.viewer"
        return [sys.executable, "-P", "-m", module, "--root", str(self.root)]

    def _start_viewer(self) -> subprocess.Popen:
        """Start the window in a process of its own, which the server does not end.

        It takes none of the server's streams: stdout carries the protocol.

        Raises:
            ValueError: ``[viewer_failed]`` when the process cannot be started.
        """
        if sys.platform == "win32":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            platform = {"creationflags": flags}
        else:
            platform = {"start_new_session": True}
        try:
            process = subprocess.Popen(
                self._viewer_command(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **platform,
            )
        except OSError as exc:
            raise refuse(
                Refusal.VIEWER_FAILED,
                "the window could not be started.",
                fix="tell the person, and go on without the window",
            ) from exc
        # collects the exit code, so that no zombie stays
        threading.Thread(target=process.wait, daemon=True).start()
        self._viewer_process = process
        return process

    def _await_viewer(
        self, process: subprocess.Popen, token: CancelToken | None
    ) -> bool:
        """Dial until the window answers or the time is over.

        Args:
            process: The window that was started.
            token: The cancel token of the call.

        Returns:
            True once the window answers; False when it is still starting after
            :data:`VIEWER_START_TIMEOUT` seconds.

        Raises:
            ValueError: ``[viewer_failed]`` when the process has ended;
                ``[cancelled]`` when the call was cancelled.
        """
        deadline = time.monotonic() + VIEWER_START_TIMEOUT
        while True:
            self._watch.retry()  # a dial while the window comes up may fail
            self._watch.poll()
            if self._viewer_answers(token):
                return True
            if process.poll() is not None:
                raise refuse(
                    Refusal.VIEWER_FAILED,
                    "the window closed at once.",
                    fix="another window may be open on this folder and serve "
                    "another session, or this machine has no screen: ask the "
                    "person, or go on without the window",
                )
            _refuse_cancelled(token)
            if time.monotonic() >= deadline:
                return False
            time.sleep(_VIEWER_START_STEP)

    def setup_viewer_optimizer(
        self,
        handle: str,
        variables: list[dict[str, Any]],
        operands: list[dict[str, Any]],
        floors: str | dict[str, float | None] | None = "default",
    ) -> dict[str, Any]:
        """Set up the optimizer in the watch window, for the person to run.

        Use it when the person asks to have the optimizer prepared so that they
        go on by hand, never on your own account: it replaces what their
        Optimization panel shows. Nothing is run and nothing under a handle
        changes. The person presses Run, and Apply when the run did not
        converge; then call get_viewer_lens.

        The arguments are those of optimize, without a default merit and without
        a budget. The window knows Optiland's own operands only, and one
        wavelength per row: an rms_spot_size row with wavelength "all" becomes a
        row per wavelength, which does not hold the colors together. The window
        measures an edge at the paraxial beam heights, this tool at the traced
        beam: an edge floor that has no value at the paraxial heights, or is
        broken only at them, is left out and named in a ``window_edges`` warning.
        The window knows no mounting rim: for a lens with one, ``window_edges``
        also says that it holds edges at the beam.

        Args:
            handle: The lens; a zoom is refused.
            variables: 1 to 60 variables, as optimize takes them.
            operands: 1 to 200 operands of Optiland's own, as optimize takes
                them; at most 200 after the split by wavelength. For spot rows give
                ``"distribution": "uniform", "num_rays": 12``: with an uneven
                pattern or few rays Run can then lower the merit and enlarge the
                spot. A spot row without ``distribution`` gets those values, or its
                own higher ``num_rays``. A row names its operand with ``name``;
                ``type`` is for variables. An rms_spot_size row needs
                ``surface_number`` (-1 is the image). Unlike in optimize,
                a weight may be over 3 here.
            floors: As in optimize.

        Returns:
            ``handle``; ``sent``: whether the window took the setup, False when a
            gate failed and nothing was sent; ``gates`` and ``failing_gate``
            (null or its name), as a dry run of optimize gives them; ``floors``,
            the floors applied; ``warnings`` (among them ``spot_pattern``);
            ``rows``: ``variables``,
            ``operands`` (all rows sent, floor rows included), ``floors`` (floor
            rows among them) and ``split`` (given rows that became several).

        Raises:
            ValueError: the refusals of optimize's arguments, except the weight
                limit, among them ``[optic_refused]`` for a radius variable on a
                surface that is flat or has |radius| of 1e6 mm or more;
                ``[unsupported_system]`` for a zoom; ``[bad_input]`` for an
                operand or a wavelength the window cannot hold, or an edge row
                of yours it cannot read; ``[out_of_range]`` for more than 200
                operands after the split or more than 500 rows in all;
                ``[no_viewer]``, ``[viewer_no_answer]``, ``[viewer_busy]``,
                ``[viewer_edited]`` the person has edited the lens in the window,
                ``[viewer_failed]`` and ``[cancelled]``.
        """
        with self._exclusive():
            original = self._get(handle)
            _require_drawable_system(original)
            rows = _opt_variables(original, variables)
            _refuse_own_operands(operands)
            ops, patterns = _spot_patterns(_opt_operands(original, operands))
            ops, origins, split = _setup_operands(original, ops)
            asked = _opt_floors_arg(floors)
            folded = fold_note(original)
            # floors read global z, these rows x and y
            if folded is not None and (
                asked is not None
                or any(op["name"] in _GLOBAL_AXIS_OPERANDS for op in ops)
            ):
                raise refuse(Refusal.UNSUPPORTED_SYSTEM, folded, fix=FOLD_FIX)
            sent: dict[str, Any] = {}
            edge_floor = asked == "default" or any(
                key in (asked or {}) for key in ("min_edge_glass", "min_edge_air")
            )

            def step(lens: Optic, problem: OptimizationProblem, added: list[Any]):
                with _fail_as("the lens could not be written for the window"):
                    wire = json_safe(lens.to_dict())
                sent["edges"] = _window_edges(lens, wire, problem, added, origins)
                held = problem.operands.operands
                floor_ids = {id(operand) for operand in added}
                sent["rows"] = {
                    "variables": len(rows),
                    "operands": len(held),
                    "floors": sum(id(operand) in floor_ids for operand in held),
                    "split": split,
                }
                sent["event"] = {
                    "what": "setup",
                    "optic": wire,
                    "setup": {
                        "variables": [_variable_entry(row) for row in rows],
                        "operands": [_operand_entry(operand) for operand in held],
                        "surfaces": len(lens.surfaces),
                    },
                }

            build = self._build_optimize(original, rows, ops, None, asked, step)
            gates = _opt_gates(build.problem, build.lens)
            failing = next((g["gate"] for g in gates if g["status"] == "fail"), None)
            warns = [
                *build.stale,
                # it recommends the default merit, which this tool cannot take
                *(w for w in build.start_notes if not w.startswith("spot_rows:")),
                *patterns,
                *build.floor_warnings,
                *([] if sent["edges"] is None else [sent["edges"]]),
            ]
            if edge_floor and handle in self._rims:
                warns.append(
                    "window_edges: the window holds edges at the beam, not at the "
                    "mounting rim of this lens (set_system). Tell the user."
                )
            with _fail_as("the lens could not be read"):
                warns += _stop_warnings(original)
            result = {
                "handle": handle,
                "sent": False,
                "gates": gates,
                "floors": build.applied,
                "warnings": warns,
                "failing_gate": failing,
                "rows": sent["rows"],
            }
            if failing is not None:
                return result
            token = CALL_TOKEN.get()
            # nothing goes out for a call that is no longer waited for
            _refuse_cancelled(token)
            status, _, reply = self._watch.request(
                sent["event"], VIEWER_REPLY_TIMEOUT, token
            )
            # An answer counts even when the call was cancelled meanwhile: the
            # window has taken the setup by then.
            if status == "cancelled":
                _refuse_cancelled(token)
            if status == "lost":
                raise refuse(Refusal.NO_VIEWER, "no viewer window is linked.")
            if status == "timeout":
                raise refuse(
                    Refusal.VIEWER_NO_ANSWER,
                    f"the viewer did not answer in {VIEWER_REPLY_TIMEOUT:g} s.",
                )
            if reply.get("ok") is not True:
                raise _setup_refusal(reply)
            result["sent"] = True
            return result

    def _viewer_lens(
        self, reply: dict[str, Any]
    ) -> tuple[Optic, list[str], list[Any] | None]:
        """Check the shape of a viewer's reply and rebuild the lens it carries.

        Args:
            reply: The parsed reply line.

        Returns:
            The rebuilt lens, with at least 2 surfaces and without pickups and
            solves, one text per link that was taken off, and, when there were
            links, the thickness of every surface as the reply gave it.

        Raises:
            ValueError: ``[viewer_busy]`` or ``[viewer_failed]``.
        """
        ok = reply.get("ok")
        if ok is False and reply.get("why") == "busy":
            raise refuse(Refusal.VIEWER_BUSY, "the viewer window is busy.")
        kept = reply.get("kept_left")
        if not (
            ok is True
            and isinstance(reply.get("optic"), dict)
            and reply.get("source") in ("edited", "unchanged")
            and type(kept) is int
            and kept >= 0
        ):
            why = "could not give its lens" if ok is False else "sent a bad reply"
            raise refuse(Refusal.VIEWER_FAILED, f"the viewer {why}.")
        try:
            data = json_restore(reply["optic"])
            texts: list[str] = []
            stated: list[Any] | None = None
            if links.has_links(data):
                lens, texts = links.lens_without_links(data)
                stated = [s["thickness"] for s in data["surface_group"]["surfaces"]]
            else:
                lens = links.lens_from_data(data)
            links.gaps_from_positions(lens)
            count = len(lens.surfaces)
        except Exception as exc:  # noqa: BLE001 - whatever it raises, refuse
            reason = f"{type(exc).__name__}: {exc}"[:200]
            raise refuse(
                Refusal.VIEWER_FAILED,
                f"the viewer's lens cannot be rebuilt ({reason}).",
            ) from exc
        if count < 2:
            raise refuse(
                Refusal.VIEWER_FAILED, "the viewer's lens has fewer than 2 surfaces."
            )
        return lens, texts, stated

    def _get(self, handle: str) -> Optic:
        try:
            lens = super()._get(handle)
        except ValueError:
            known = ", ".join(self._lenses) or "none yet"
            raise refuse(
                Refusal.UNKNOWN_HANDLE,
                f"Unknown handle '{handle}'. Known handles: {known}."
                f"{did_you_mean(str(handle), self._lenses)}",
            ) from None
        return lens

    def _store(self, lens: Optic) -> dict[str, Any]:
        handle = f"lens-{len(self._lenses) + 1}"
        self._lenses[handle] = lens
        return {
            "handle": handle,
            "num_surfaces": len(lens.surfaces),
            "readback": {
                "num_surfaces": len(lens.surfaces),
                "has_stop": _has_stop(lens),
            },
        }

    def _system_values(
        self,
        aperture_type: str,
        aperture_value: float,
        field_type: str,
        fields: list[float],
        wavelengths: list[float],
        primary_index: int,
        field_weights: list[float] | None = None,
        wavelength_weights: list[float] | None = None,
        vignetting: list[list[float]] | None = None,
        ray_aiming: str | None = None,
    ) -> dict[str, Any]:
        """Check the set_system arguments, whose bounds it documents.

        The two names are checked here, against the sets Optiland accepts,
        before any of this reaches Optiland.

        Returns:
            The checked values, keyed by argument name.
        """
        _named("aperture type", aperture_type, _APERTURE_TYPES)
        _named("field type", field_type, _FIELD_TYPES)
        values: dict[str, Any] = {
            "aperture_type": aperture_type,
            "aperture_value": _number("aperture_value", aperture_value, positive=True),
            "field_type": field_type,
            "fields": _numbers("fields", fields, _MAX_FIELDS),
            "wavelengths": _numbers(
                "wavelengths", wavelengths, _MAX_WAVELENGTHS, positive=True
            ),
            "primary_index": primary_index,
            "ray_aiming": ray_aiming,
        }
        values["field_weights"] = _weights(
            "field_weights", field_weights, len(values["fields"])
        )
        values["wavelength_weights"] = _weights(
            "wavelength_weights", wavelength_weights, len(values["wavelengths"])
        )
        values["vignetting"] = self._vignetting(vignetting, len(values["fields"]))
        if isinstance(primary_index, bool) or not isinstance(primary_index, int):
            raise refuse(Refusal.BAD_INPUT, "primary_index must be an integer.")
        if ray_aiming is not None:
            _check_ray_aiming(ray_aiming)
        return values

    def _apply_system(self, lens: Optic, values: dict[str, Any]) -> None:
        """Replace the aperture, fields and wavelengths of a copy with checked values.

        Args:
            lens: The lens to change, always a copy.
            values: What :meth:`_system_values` returned.
        """
        with _fail_as(
            "the system was not accepted",
            fix="check the system arguments (such as primary_index) and call again",
        ):
            lens.set_aperture(values["aperture_type"], values["aperture_value"])
            lens.fields.set_type(values["field_type"])
            while len(lens.fields):
                lens.fields.remove(0)
            while len(lens.wavelengths):
                lens.wavelengths.remove(0)
            for value, (vx, vy), weight in zip(
                values["fields"],
                values["vignetting"],
                values["field_weights"],
                strict=True,
            ):
                lens.fields.add(y=value, vx=vx, vy=vy, weight=weight)
            for value, weight in zip(
                values["wavelengths"], values["wavelength_weights"], strict=True
            ):
                lens.wavelengths.add(value=value, weight=weight)
            lens.wavelengths.primary_index = values["primary_index"]
            if values["ray_aiming"] is not None:
                lens.ray_tracer.set_aiming(values["ray_aiming"])
        if (
            len(lens.fields) != len(values["fields"])
            or len(lens.wavelengths) != len(values["wavelengths"])
            or lens.fields.weights != tuple(values["field_weights"])
            or lens.wavelengths.weights != tuple(values["wavelength_weights"])
        ):
            raise refuse(
                Refusal.OPTIC_REFUSED,
                "The system was not replaced cleanly; nothing changed.",
                fix="check the system arguments and call again",
            )

    @contextlib.contextmanager
    def _trial(self, handle: str) -> Iterator[None]:
        """Hold the lens the block stores under ``handle``, then put the old back.

        A tool reads a lens it is about to commit through the handle, because
        that is how ``check_lens`` and ``first_order`` take their argument. The
        block stores the new lens, reads it back and checks it; whatever it
        raises, the handle is left holding the lens it held before, so a failed
        commit cannot leave a half-built lens behind. The caller commits for
        good only after this block has been left cleanly.

        Args:
            handle: The handle the block may fill with a new lens.

        Yields:
            Nothing; the enclosed block runs with the trial lens in place.
        """
        previous = self._lenses.get(handle)
        try:
            yield
        finally:
            if previous is None:
                self._lenses.pop(handle, None)
            else:
                self._lenses[handle] = previous

    def _finish_edit(
        self,
        handle: str,
        lens: Optic,
        changed: Any,
        *,
        unchanged: bool,
        zoom: Zoom | None = None,
    ) -> dict[str, Any]:
        """Swap an edited copy into the session, or refuse a write with no effect.

        Args:
            handle: The handle whose lens is replaced.
            lens: The edited copy.
            changed: The rows the call changed, re-read from ``lens``.
            unchanged: Whether the caller has established that the edit changes
                nothing. Only explicit edits ask; an operation that may
                legitimately move nothing reports the size of its change.
            zoom: The new table, when the edit changes the table of a zoom too.
                Every position is built from it and the edited lens before lens
                and table are stored.

        Returns:
            ``handle``, ``changed``, ``readback`` (the surfaces re-read from the
            lens), the system ``check`` and ``warnings``. The read-back and the
            check are computed before the handle is swapped, so a failure in
            either is an ``[optic_refused]`` refusal that leaves the handle on
            the old lens.
        """
        if unchanged:
            raise refuse(
                Refusal.NO_EFFECT, "The lens already has this; nothing changed."
            )
        warns: list[str] = []
        _update_paraxial(lens, warns)
        if zoom is not None:
            with _zoom_errors():
                for index in range(1, len(zoom.names)):
                    position_lens(lens, zoom, index)
        # Read the new lens back and check it while the handle still shows the
        # old one: _state and check_lens run on the lens, and a failure puts
        # the old lens back before anything escapes.
        with self._trial(handle), _fail_as(f"the edit of '{handle}' was refused"):
            self._lenses[handle] = lens
            readback = _state(lens)
            check = self.check_lens(handle)
        notes = [*warns, *_stop_warnings(lens), *self._zoom_note(handle)]
        # last: nothing that can raise runs after lens and table are stored
        self._lenses[handle] = lens
        if zoom is not None:
            self._zooms[handle] = zoom
        return {
            "handle": handle,
            "changed": changed,
            "readback": readback,
            "check": check,
            "warnings": notes,
        }

    @staticmethod
    def _vignetting(
        vignetting: list[list[float]] | None, count: int
    ) -> list[tuple[float, float]]:
        if vignetting is None:
            return [(0.0, 0.0)] * count
        if not isinstance(vignetting, list | tuple) or len(vignetting) != count:
            raise refuse(
                Refusal.BAD_INPUT,
                f"vignetting must have {count} entries, one per field.",
            )
        rows = []
        for i, pair in enumerate(vignetting):
            if not isinstance(pair, list | tuple) or len(pair) != 2:
                raise refuse(Refusal.BAD_INPUT, f"vignetting[{i}] must be [vx, vy].")
            vx, vy = (_number(f"vignetting[{i}]", v) for v in pair)
            if not (0.0 <= vx < 1.0 and 0.0 <= vy < 1.0):
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"vignetting[{i}] values must be from 0 up to but not including 1.",
                )
            rows.append((vx, vy))
        return rows

    def _ensure_store_dir(self, name: str) -> Path:
        """Return ``<root>/<name>``, making it when missing, or refuse.

        The folder is created only if missing and only as a real directory
        directly under the resolved root: one that is a
        symbolic link — or, on Windows, an NTFS junction, which is not a real
        folder either — is refused ``[symlink]``; one that exists but is not a
        folder is refused ``[write_failed]``; any ``OSError`` on the probes or
        the creation is ``[write_failed]`` too. All three give the same fix,
        because no tool that writes there takes a path a caller could choose
        instead.

        Args:
            name: The folder, ``candidates`` or ``trail``.

        Returns:
            The folder under the root.
        """
        store = self.root / name
        fix = _store_fix(name)
        try:
            try:
                info = os.lstat(store)
            except FileNotFoundError:
                # another session on this root may make it meanwhile
                with contextlib.suppress(FileExistsError):
                    store.mkdir()
                info = os.lstat(store)
            is_folder = stat.S_ISDIR(info.st_mode)
            if _is_link(store, info) or (
                is_folder and store.resolve().parent != self.root
            ):
                raise refuse(
                    Refusal.SYMLINK,
                    f"'{name}' under the root is a symbolic link or a junction; "
                    "refusing to write through it.",
                    fix=fix,
                )
            if not is_folder:
                raise refuse(
                    Refusal.WRITE_FAILED,
                    f"'{name}' exists under the root and is not a folder",
                    fix=fix,
                )
        except (OSError, RuntimeError) as exc:
            raise refuse(
                Refusal.WRITE_FAILED,
                f"Could not prepare the '{name}' folder: {exc}",
                fix=fix,
            ) from exc
        return store

    def _claim_trail_file(self, folder: Path) -> Path:
        """Create the next numbered file of ``trail/``, empty, and return it.

        The number is one more than the highest there. The create is exclusive,
        so it overwrites nothing and follows no link; a number another writer
        took meanwhile is passed over.

        Args:
            folder: The ``trail`` folder.

        Returns:
            The file this call created.

        Raises:
            OSError: When the folder cannot be read or the file not be created,
                ``FileExistsError`` when 100 numbers in a row are taken.
        """
        taken = [
            int(found[1])
            for entry in os.listdir(folder)
            if (found := _TRAIL_NAME_RE.fullmatch(entry))
        ]
        first = max(taken, default=0) + 1
        for number in range(first, first + _TRAIL_TRIES):
            target = folder / f"{number:03d}.json"
            try:
                os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
            return target
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST))

    def _save_run(
        self,
        lens: Optic,
        record: dict[str, Any],
        *,
        rows: list[dict[str, Any]],
        ops: list[dict[str, Any]],
        maxiter: int,
        notes: list[str],
        zoom: Zoom | None = None,
        rim: design_verify.Rim | None = None,
    ) -> tuple[str | None, list[str]]:
        """Write the file of a kept run as ``trail/<NNN>.json``, if it can be.

        The arguments are those of :func:`_run_file`. The run is kept whatever
        happens here: a failure is a warning and leaves no file behind. The
        warning never holds the error's text, which can name the root's path.

        Returns:
            The file's root-relative name, or None, and the warnings.
        """
        try:
            data = _run_file(
                lens,
                record,
                rows=rows,
                ops=ops,
                maxiter=maxiter,
                notes=notes,
                zoom=zoom,
                rim=rim,
            )
            folder = self._ensure_store_dir(_TRAIL_DIR)
            target = self._claim_trail_file(folder)
            try:
                self._replace_bytes(target, data)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.remove(target)
                raise
        except Exception as exc:  # noqa: BLE001 - the run stands without its file
            why = _refusal_code(exc)
            if why is None:
                why = type(exc).__name__
                if getattr(exc, "strerror", None):
                    why += f": {exc.strerror}"
            return None, [
                "trail_not_saved: the run is kept, but its file could not be "
                f"written ({why})"
            ]
        return f"{_TRAIL_DIR}/{target.name}", []

    def _store_unreadable(self, rel: str, why: BaseException) -> ValueError:
        """The refusal for a store file no bytes can be got out of."""
        return refuse(
            Refusal.OPTIC_REFUSED,
            f"the candidate store file '{rel}' cannot be read: {why}",
            fix=_STORE_READ_FIX,
        )

    def _read_store_file(self, filename: str) -> bytes | None:
        """Read one file of the candidate store, or refuse, or answer None.

        ``filename`` is a bare name inside the store folder, built by this
        module from a validated name, seq and label, so no caller can steer
        the read elsewhere. The bytes come back raw: a candidate's bytes are
        hashed as they stand, and only the manifest reader turns bytes into
        text. ``Path.exists`` is never asked, because it
        follows a link and answers no for a dangling one; the folder and the
        file are each probed once with ``os.lstat``, the folder first, and a
        link or a junction anywhere on the way is refused.

        Args:
            filename: The file's name inside ``candidates``.

        Returns:
            The file's bytes, or ``None`` when the folder or the file is not
            there — the caller decides what a missing file means.
        """
        store = self.root / _STORE_DIR
        rel = f"{_STORE_DIR}/{filename}"
        folder_fix = _store_fix(_STORE_DIR)
        try:
            folder = os.lstat(store)
            folder_link = _is_link(store, folder)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise self._store_unreadable(_STORE_DIR, exc) from exc
        if folder_link:
            raise refuse(
                Refusal.SYMLINK,
                f"'{_STORE_DIR}' under the root is a symbolic link or a "
                "junction; refusing to read the store through it.",
                fix=folder_fix,
            )
        if not stat.S_ISDIR(folder.st_mode):
            raise refuse(
                Refusal.WRITE_FAILED,
                f"'{_STORE_DIR}' exists under the root and is not a folder",
                fix=folder_fix,
            )
        target = store / filename
        try:
            info = os.lstat(target)
            linked = _is_link(target, info)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise self._store_unreadable(rel, exc) from exc
        if linked:
            raise refuse(
                Refusal.SYMLINK,
                f"'{rel}' is a symbolic link or a junction; refusing to read it.",
                fix=_store_fix(rel),
            )
        if stat.S_ISDIR(info.st_mode):
            raise refuse(
                Refusal.IS_DIRECTORY,
                f"'{rel}' is a directory.",
                fix=_store_fix(rel),
            )
        try:
            return target.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise self._store_unreadable(rel, exc) from exc

    def _read_manifest(self, name: str) -> tuple[list[dict[str, Any]], bytes | None]:
        """A design's manifest rows, and the bytes they were read from.

        No manifest is no rows; a manifest that cannot be decoded, parsed or
        matched against the schema is refused, never quietly reset to empty —
        an emptied manifest would hand out a seq that already stands on disk.
        The bytes come back too, so ``promote_best`` can put them back when
        its keeper write fails.

        Args:
            name: The validated design name.

        Returns:
            The rows in seq order, and the file's bytes, or ``None`` when
            there is no manifest.
        """
        filename = _manifest_filename(name)
        rel = f"{_STORE_DIR}/{filename}"
        raw = self._read_store_file(filename)
        if raw is None:
            return [], None
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise self._store_unreadable(rel, exc) from exc
        try:
            data = json.loads(text, parse_constant=_no_constant)
        except (ValueError, RecursionError) as exc:
            # A manifest nested past the parser's own depth limit is as
            # unreadable as one that is not JSON at all, and RecursionError
            # is not a ValueError: catching it keeps the refusal coded here
            # instead of an error whose text the MCP layer hides.
            raise refuse(
                Refusal.OPTIC_REFUSED,
                f"the manifest '{rel}' cannot be read: {exc}",
                fix=_STORE_READ_FIX,
            ) from exc
        return _validate_manifest(data, name, rel), raw

    def _grade_record(
        self,
        graded: dict[str, Any],
        criteria_path: str,
    ) -> dict[str, Any]:
        """What the manifest records about a grade.

        The path is the root-relative POSIX form of the file ``grade`` really
        read, and the hash is the one ``grade`` took for exactly those bytes.
        """
        target = self._resolve_criteria(criteria_path)[0]
        return {
            "verdict": graded["verdict"],
            "why": graded["why"],
            "criteria_path": target.relative_to(self.root).as_posix(),
            "criteria_sha256": graded["criteria_sha256"],
        }

    def _is_promotable(self, row: dict[str, Any]) -> bool:
        """True when a row's recorded verdicts are enough to keep it."""
        if row["verify"]["verdict"] != "pass":
            return False
        grade = row["grade"]
        return grade is None or grade["verdict"] == "pass"

    def _not_promotable(self, name: str, seq: int, row: dict[str, Any]) -> str:
        """The message naming the verdict that barred the row."""
        verdict = row["verify"]["verdict"]
        why = f"candidate {name} seq {seq} is not promotable: verify {verdict}"
        grade = row["grade"]
        if grade is not None:
            why += f", grade {grade['verdict']}"
        return why

    def _replace_bytes(self, target: Path, data: bytes) -> None:
        """Put ``data`` at ``target`` through a temp file beside it.

        The writer's own pattern: ``mkstemp`` in the
        target's folder, write, then one ``os.replace``. Any exception the
        filesystem raises travels on unchanged, because what a failure means
        depends on where it stands; a half-written temp file never stays.
        """
        temp: str | None = None
        try:
            fd, temp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
            os.close(fd)
            Path(temp).write_bytes(data)
            os.replace(temp, target)
            temp = None
        finally:
            if temp is not None:
                with contextlib.suppress(OSError):
                    os.remove(temp)

    def _write_store_bytes(
        self,
        target: Path,
        rel: str,
        data: bytes,
        *,
        fix: str,
    ) -> None:
        """Write a store file, or refuse ``[write_failed]`` with ``fix``."""
        try:
            self._replace_bytes(target, data)
        except Exception as exc:
            raise refuse(
                Refusal.WRITE_FAILED,
                f"Could not write '{rel}': {exc}",
                fix=fix,
            ) from exc

    def _restore_manifest(self, target: Path, previous: bytes) -> bool:
        """Put the manifest back to ``previous``; True when the bytes are back.

        Best effort: a keeper must not stand while its record says something
        else, so the record is
        written first and taken back the moment the keeper fails. The only
        caller reaches this after a row was read, so a manifest stands on
        disk and its bytes are in hand; anything the restore itself raises
        simply answers False.
        """
        try:
            self._replace_bytes(target, previous)
        except Exception:
            return False
        return True

    def _resolve_write(
        self,
        path: str,
        overwrite: bool,
        suffix: str | tuple[str, ...] = ".json",
        *,
        fix: str | None = None,
    ) -> Path:
        """Return the file to write for ``path``, or refuse before writing.

        A path that is not a string, or holds a null byte, is refused
        ``[bad_input]`` first of all: neither is a name any part of the
        filesystem can answer for, and what they raise downstream depends on
        the platform rather than on this tool. ``suffix`` is the file type
        the caller produces: a name with any other suffix is refused
        ``[bad_file_type]``, which names the expected suffix. The parent
        folder must already exist — the writers never create one — and any
        ``OSError`` or ``RuntimeError`` from the filesystem probes (the
        resolve and the ``is_dir``/``is_symlink``/``exists`` asks) is a
        lookup the tool cannot complete, refused ``[write_failed]``.

        Args:
            path: The file path, relative to the root or absolute within it.
            overwrite: Replace the file if it exists.
            suffix: The suffix the written file must carry, default
                ``".json"``, the one every writer that comes here asks for;
                a tuple lists several that are all allowed.
            fix: A caller's own remedy for the path refusals (outside-root,
                missing-folder, symbolic-link, directory and probe-guard):
                the defaults tell the caller to pass or choose a path, which
                advice a caller that derives the path itself — the candidate
                store, whose two tools take no path argument — must replace.
                ``None`` keeps each code's default.

        Returns:
            The resolved file, ready to be written atomically.
        """
        if not isinstance(path, str):
            raise refuse(Refusal.BAD_INPUT, f"path must be a string, got {path!r}.")
        if "\x00" in path:
            raise refuse(
                Refusal.BAD_INPUT,
                f"path must not contain a null byte, got {path!r}.",
            )
        outside = refuse(
            Refusal.OUTSIDE_ROOT,
            f"'{path}' is outside the root directory {self.root}.",
            fix=fix,
        )
        lexical = Path(os.path.abspath(self.root / path))
        if not any(
            lexical.is_relative_to(root) for root in (self.root, self._given_root)
        ):
            raise outside
        allowed = (suffix,) if isinstance(suffix, str) else tuple(suffix)
        if lexical.suffix.lower() not in (item.lower() for item in allowed):
            quoted = [f"'{item}'" for item in allowed]
            names = (
                quoted[0]
                if len(quoted) == 1
                else ", ".join(quoted[:-1]) + f" or {quoted[-1]}"
            )
            raise refuse(
                Refusal.BAD_FILE_TYPE,
                f"only {names} files are written here; '{path}' does not name one.",
                fix=f"use a {names} file name under the root",
            )
        # The defaults of the two sites that speak of the folder itself; an
        # empty fix is a programming error (refuse() says so), so it is never
        # silently replaced: only None means "keep the code's default".
        folder_fix = "save into an existing folder under the root"
        probe_fix = (
            "pass a path under the root the server can look up, or "
            "repair the folder the reason names"
        )
        try:
            parent = lexical.parent.resolve()
            if not parent.is_relative_to(self.root):
                raise outside
            if not parent.is_dir():
                raise refuse(
                    Refusal.NOT_FOUND,
                    f"The folder of '{path}' does not exist.",
                    fix=fix if fix is not None else folder_fix,
                )
            target = parent / lexical.name
            if target.is_symlink():
                raise refuse(
                    Refusal.SYMLINK,
                    f"'{path}' is a symbolic link; refusing to write it.",
                    fix=fix,
                )
            if target.is_dir():
                raise refuse(
                    Refusal.IS_DIRECTORY,
                    f"'{path}' is a directory.",
                    fix=fix,
                )
            if target.exists() and not overwrite:
                raise refuse(
                    Refusal.EXISTS,
                    f"'{path}' exists.",
                    fix="pass overwrite=True to replace it",
                )
        except (OSError, RuntimeError) as exc:
            raise refuse(
                Refusal.WRITE_FAILED,
                f"Could not look up '{path}': {exc}",
                fix=fix if fix is not None else probe_fix,
            ) from exc
        return target

    def _resolve_criteria(self, path: str) -> tuple[Path, bytes]:
        """Return the criteria file and its bytes, or refuse before grading.

        The read rule of ``load_lens``, told in the order that answers first:
        outside the root (a symbolic link that leads out of it included) before
        what is simply not there, a directory before a name with the wrong
        suffix, and both before anything is read from disk. The codes are the
        ones save_lens uses for the same kinds of trouble, so a client branches
        on one code for a read and a write alike.

        Args:
            path: A ``.json`` file inside the server's root directory.

        Returns:
            The resolved file and its bytes, read once so that the hash the
            tool reports is the hash of exactly what was graded.

        Raises:
            ValueError: ``[bad_input]`` for a path that is not a string, holds a
                null byte, cannot be looked up or cannot be read; ``[outside_root]``,
                ``[not_found]``, ``[is_directory]`` or ``[bad_file_type]`` for
                what is not a readable file inside the root.
        """
        if not isinstance(path, str):
            raise refuse(
                Refusal.BAD_INPUT,
                f"criteria_path must be a string, got {path!r}.",
            )
        if "\x00" in path:
            raise refuse(
                Refusal.BAD_INPUT,
                f"criteria_path must not contain a null byte, got {path!r}.",
            )
        outside = refuse(
            Refusal.OUTSIDE_ROOT, f"'{path}' is outside the root directory {self.root}."
        )
        lexical = Path(os.path.abspath(self.root / path))
        if not any(
            lexical.is_relative_to(root) for root in (self.root, self._given_root)
        ):
            raise outside
        # resolve, exists and is_dir ask the filesystem, which can answer with an
        # error (a name too long, a symbolic link loop, a folder that may not be
        # read) instead of a yes or a no: that is a path the tool cannot use.
        try:
            resolved = lexical.resolve()
            if not resolved.is_relative_to(self.root):
                raise outside
            exists = resolved.exists()
            is_dir = exists and resolved.is_dir()
        except (OSError, RuntimeError) as exc:
            message = f"Could not look up '{path}': {exc}"
            raise refuse(
                Refusal.BAD_INPUT,
                message,
                fix="pass the path of a readable .json criteria file under the root",
            ) from exc
        if not exists:
            raise refuse(
                Refusal.NOT_FOUND,
                f"No such criteria file: '{path}'.",
                fix="pass the path of an existing .json criteria file under the root",
            )
        if is_dir:
            raise refuse(
                Refusal.IS_DIRECTORY,
                f"'{path}' is a directory.",
                fix="pass the path of a .json criteria file under the root",
            )
        if resolved.suffix.lower() != ".json":
            raise refuse(
                Refusal.BAD_FILE_TYPE,
                f"grade reads '.json' criteria files only, not '{path}'.",
                fix="use a '.json' file name under the root",
            )
        try:
            return resolved, resolved.read_bytes()
        except OSError as exc:
            message = f"Could not read '{path}': {exc}"
            raise refuse(
                Refusal.BAD_INPUT,
                message,
                fix="pass the path of a readable .json criteria file under the root",
            ) from exc

    @staticmethod
    def _thermal_number(
        name: str, value: Any, low: float, high: float, *, open_low: bool = False
    ) -> float:
        """Check a thermal number: a finite non-bool float in ``[low, high]``.

        Args:
            name: The argument's name for the message.
            value: The value to check.
            low: The lower bound.
            high: The upper bound.
            open_low: When True the lower bound itself is refused.

        Returns:
            The value as a float.
        """
        number = _number(name, value)
        if number < low or number > high or (open_low and number == low):
            bracket = "(" if open_low else "["
            raise refuse(
                Refusal.OUT_OF_RANGE,
                f"{name} must be in {bracket}{low:g}, {high:g}], got {value!r}.",
            )
        return number

    def lens_at_temperature(
        self,
        handle: str,
        temperature: float,
        reference_temperature: float = 20.0,
        mount_cte: float = 23.6e-6,
        medium_cte: dict[str, float] | None = None,
        pressure: float = 1.0,
        focus_shift_temperatures: list[float] | None = None,
    ) -> dict[str, Any]:
        """Return a new handle for a lens at another temperature.

        Optiland's thermal model (optic_at_temperature) expands every surface,
        thickness and aperture by the glass's expansion coefficient (the mount's
        for air spaces) and evaluates each glass at the new temperature and
        pressure. The source lens is not changed; measure the new handle with
        the usual tools. A glass whose catalogue data has no thermal index
        coefficients keeps its room-temperature index: those media are listed
        in ``no_thermal_index_data`` with a warning. The distance to a near
        object is held (at the edge of surface 1).

        Args:
            handle: A handle returned by load_lens or new_lens; a lens that is
                already at a temperature is refused.
            temperature: The new temperature in degrees C, from -100 to 200.
            reference_temperature: The temperature the lens is designed at, in
                degrees C, from -100 to 200.
            mount_cte: The mount's expansion in 1/K, from -5e-6 to 250e-6.
            medium_cte: Expansion overrides in 1/K keyed by the surface index
                (as a string such as "2") whose following medium is a solid,
                for a glass with no expansion data.
            pressure: The pressure in atm, above 0 and at most 10.
            focus_shift_temperatures: 2 to 9 temperatures in degrees C for
                Optiland's thermal focus-shift table, or null for none.

        Returns:
            ``handle`` (the new lens) and ``source``; ``efl`` with the
            ``reference`` value (the lens at the reference temperature, so a
            like-for-like baseline) and ``at_temperature``; ``focus_shift``
            (``temperatures``, ``defocus_mm``, ``focal_length_change_mm``, or
            null); ``no_thermal_index_data`` rows of ``surface`` and
            ``material``; and ``warnings``.
        """
        with self._exclusive():
            source = self._get(handle)
            _require_drawable_system(source)
            low, high = -100.0, 200.0
            temp = self._thermal_number("temperature", temperature, low, high)
            ref = self._thermal_number(
                "reference_temperature", reference_temperature, low, high
            )
            mount = self._thermal_number("mount_cte", mount_cte, -5e-6, 250e-6)
            atm = self._thermal_number("pressure", pressure, 0.0, 10.0, open_low=True)
            with _fail_as("lens_at_temperature failed"):
                overrides = self._thermal_medium_cte(source, medium_cte)
            shifts = None
            if focus_shift_temperatures is not None:
                if not isinstance(focus_shift_temperatures, list | tuple):
                    raise refuse(
                        Refusal.BAD_INPUT,
                        "focus_shift_temperatures must be a list of numbers.",
                    )
                if not 2 <= len(focus_shift_temperatures) <= 9:
                    raise refuse(
                        Refusal.OUT_OF_RANGE,
                        "focus_shift_temperatures must hold 2 to 9 temperatures, "
                        f"got {len(focus_shift_temperatures)}.",
                    )
                shifts = [
                    self._thermal_number(f"focus_shift_temperatures[{i}]", t, low, high)
                    for i, t in enumerate(focus_shift_temperatures)
                ]
            with _fail_as("lens_at_temperature failed"):
                try:
                    new, fields = thermal.lens_at_temperature(
                        source, temp, ref, mount, overrides, atm, shifts
                    )
                except UnsupportedParaxialGeometryError as exc:
                    raise refuse(
                        Refusal.UNSUPPORTED_SYSTEM,
                        str(exc)[:300],
                        fix="thermal is supported for unfolded systems only",
                    ) from exc
                except ValueError as exc:
                    if "coefficient of thermal expansion" not in str(exc):
                        raise
                    raise refuse(
                        Refusal.UNSUPPORTED_SYSTEM,
                        str(exc)[:300],
                        fix="pass medium_cte={'<surface>': value}",
                    ) from exc
            # Stored last: a refusal above never leaves a handle behind.
            stored = self._store(new)
            self._set_rim(stored["handle"], self._rims.get(handle))
            return {"handle": stored["handle"], "source": handle, **fields}

    def _thermal_medium_cte(
        self, source: Optic, medium_cte: dict[str, float] | None
    ) -> dict[int, float] | None:
        """Check ``medium_cte`` and return it keyed by int, or None when empty.

        Args:
            source: The lens the overrides are for.
            medium_cte: The caller's mapping from surface-index strings to 1/K.

        Returns:
            The overrides keyed by surface index, or None for none.
        """
        if medium_cte is None:
            return None
        if not isinstance(medium_cte, dict):
            raise refuse(
                Refusal.BAD_INPUT,
                "medium_cte must be a mapping of surface index to 1/K.",
            )
        if not medium_cte:
            return None
        solid = thermal.solid_surfaces(source)
        last = len(source.surfaces) - 2
        result: dict[int, float] = {}
        for key, value in medium_cte.items():
            if not isinstance(key, str) or not re.fullmatch(r"0|[1-9][0-9]*", key):
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"medium_cte key {key!r} must be a surface index such as '2'.",
                )
            index = int(key)
            if index > last:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"medium_cte key {key!r} must be a surface index from 0 to {last}.",
                )
            if index not in solid:
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"medium_cte key {key!r}: the medium after surface {index} "
                    "is not a solid.",
                    fix=f"use one of the solid-medium surfaces {solid}",
                )
            result[index] = self._thermal_number(
                f"medium_cte[{key!r}]", value, -5e-6, 250e-6
            )
        return result

    def tolerance_sensitivity(
        self,
        handle: str,
        operands: list[dict[str, Any]],
        tolerances: list[dict[str, Any]] | None = None,
        table: dict[str, Any] | None = None,
        table_surfaces: list[int] | None = None,
        compensator: str = "quick_focus",
        max_seconds: float = 60,
        top: int | None = None,
    ) -> dict[str, Any]:
        """Sweep each tolerance to its two limits and report what each costs.

        Runs Optiland's sensitivity analysis on a copy of the lens: every
        tolerance is applied alone at its lower and its upper limit, and the
        operands are evaluated each time. Nothing about the lens changes. The
        result lists one row per perturbation and an RSS estimate of the
        combined effect (null when the run stopped early). A folded lens is
        refused.

        On a zoom the lens is toleranced as one built lens: every tolerance acts
        with the same deviation at all positions, a gap that moves included. An
        operand row stands on every position, or on one with "position" (index,
        from 0). "quick_focus" refocuses each position by itself; "none" leaves
        the image plane where the design has it. A form error is sized over the
        largest beam of all positions. The time grows with the number of
        positions. At most 6 operands in all, so on 4 positions one row without a
        position.

        Give ``tolerances`` (rows), ``table``, or both.

        ``table`` maps a tolerance type to its size: a number (symmetric),
        ``{"limit": x}`` or ``{"minus": a, "plus": b}``. Optiland places each
        type on every matching part: radius, fringes, conic, irregularity,
        surface_decenter and surface_tilt on every refracting or reflecting
        surface (radius and conic on curved ones only); thickness on every gap
        next to one, except the gap in front of the image; element_decenter,
        element_tilt and element_roll on every run of surfaces with glass
        between them (a cemented group is one element); index and abbe on every
        glass. Decenters and tilts are added once for x and once for y. Fringes
        and radius describe the same error: give one. The image surface and the
        last gap are not in the table; add a row for them (a detector tilt is
        surface_tilt on the image surface). The object distance is not either: a
        thickness row on surface 0, for a near object. ``table_surfaces``
        restricts the table to these surfaces; an element counts by its first
        surface.

        A row for a part the table also covers (same label) replaces the
        table's one; other rows are added. The list is every row, in the given
        order, then what is left of the table in Optiland's order; it holds 1
        to 200 tolerances. Read ``tolerances`` back to see what it became.

        A tolerance row is ``{"type": name, "limit": x}`` (symmetric) or
        ``{"type": name, "minus": a, "plus": b}``. The types are abbe, conic,
        element_decenter, element_roll, element_tilt, fringes, index,
        irregularity, radius, surface_decenter, surface_tilt and thickness.
        Surface types take ``"surface"``; element types take ``"first"`` and
        ``"last"`` (surface indices); surface_decenter, surface_tilt,
        element_decenter and element_tilt take ``"axis"`` ("x" or "y");
        element_tilt and element_roll take an optional ``"pivot"`` distance.
        Units are those of the type: lens units, degrees, fringes or index.
        A form error (fringes, irregularity) is sized over the beam traced on
        the surface.

        An operand row is ``{"type": "rms_wavefront" or "rms_spot_size",
        "Hx": x, "Hy": y}`` with an optional ``"wavelength"`` (um, default the
        primary). rms_wavefront is sampled by Gaussian quadrature with piston and
        tilt removed, and its ``"num_rays"`` (3 to 32, default 6) is the number of
        pupil rings; ``num_rays`` is for rms_wavefront only, a spot uses a fixed
        pattern of rays (in one color a fixed even pattern of 1024 rays).
        On rms_wavefront a ray that fails (it misses a surface or is totally
        reflected) gives no value, at one color and with "all"; a ray cut by an
        aperture is left out.
        ``"wavelength": "all"`` is for both operand types. On rms_wavefront
        it takes all wavelengths together with the lens's
        weights, about the primary chief-ray image point, with a piston removed
        per wavelength and one tilt for all, as the metric rms_wfe_poly_waves
        and Zemax's RWCE with all wavelengths; its label is
        "<index>: rms wavefront all".
        On rms_spot_size it is the spot of all wavelengths about their common
        centroid with the lens's own color weights: it is grade's and evaluate's
        rms_spot_um (here in mm), so a threshold on it is grade's when the
        criteria file sets no other weights, and its label is
        "<index>: rms spot all"; a ray that fails only at the very edge of the
        pupil is not seen. It takes about three times as long as one color on a
        lens with three colors.
        Without "all" an operand is at one wavelength, a spot on 1024 even rays;
        rms_wavefront then does not see lateral color (a limit called
        polychromatic needs "all"), and grade's RMS spot is polychromatic, so a
        spot threshold on one color is not grade's.
        Labels start with the index of the row sent; two rows of one type and
        wavelength mode differ only in it. Operand values are in mm for
        rms_spot_size and in waves for rms_wavefront (evaluate and grade give
        spots in um).

        ``compensator`` "quick_focus" moves the image along z before each
        evaluation, to the smallest RMS spot about its centroid of the on-axis
        field (0, 0) at the primary wavelength, whatever the operands' fields
        and also for an "all" operand.

        STOP, a client cancel or ``max_seconds`` ends the run and keeps what is
        done; a person watching in the GUI can press STOP, and the run then ends
        with stop_reason ``cancelled``.
        After max_seconds a ``time_limit`` warning says how much that is, what is
        missing, and which max_seconds would do or what shortens the call. Many
        tolerances on a zoom, above all with wavelength "all", need more than the
        default.

        Args:
            handle: The lens to tolerance.
            operands: 1 to 6 operand rows, as above.
            tolerances: Tolerance rows, as above, or null.
            table: Tolerance type to size, as above, or null.
            table_surfaces: Surface indices from 1 to the last before the
                image, or null for all; only with a table.
            compensator: "quick_focus" or "none".
            max_seconds: Wall-clock budget, 1 to 300.
            top: 1 to 200, or null. Return only the rows of the ``top``
                tolerances with the largest share, both limits each, largest
                first. A tolerance's change of an operand is the larger absolute
                change from nominal of its two limits; its share is the largest,
                over the operands, of change over the root of the summed squares
                of all finite changes of that operand (0 for a root of 0 or a
                null nominal). Tolerances with a value that is not finite come
                first. rss stays over all tolerances. A run that stopped early
                returns all its rows in run order.

        Returns:
            handle, operands (labels; on a zoom "<index of the row sent>: <type>
            at <position name>"), on a zoom positions (the position of each
            operand), nominal (per operand, or null), rows
            (perturbation, value, results per operand), rss (operand,
            nominal, rss_change, estimate, or null), tolerances (tolerance,
            minus, plus, one per entry of the list), tolerances_total,
            tolerances_covered (how many had both limits evaluated, counted
            before top), compensator, stop_reason ("done", "cancelled" or
            "max_seconds"), run_time_s and
            ``warnings`` (empty; first a ``time_limit`` warning when max_seconds
            ended the run; on a zoom with quick_focus a ``zoom_refocus``
            warning; with fringes or irregularity a ``form_sizes`` warning when
            not every ray could be traced (on a zoom it names the positions);
            and one
            ``ray_aiming`` warning when a nominal value changes with rays aimed at
            the real stop or has none there; it is not looked at after STOP or
            max_seconds).
            A value that is not finite is null.

        Raises:
            ValueError: ``[unknown_handle]``; ``[no_stop]`` or
                ``[unsupported_system]`` for a lens that cannot be traced;
                ``[bad_input]`` for a wrong type, a missing or unknown key or
                a bool where a number belongs; ``[unknown_name]`` for a type,
                axis or compensator that does not exist; ``[out_of_range]``
                for a count, surface, limit or budget out of bounds;
                ``[optic_refused]`` when Optiland cannot build or run it. A zoom
                with a pickup or a solve is ``[unsupported_system]``.
        """
        with self._exclusive():
            original = self._get(handle)
            _require_drawable_system(original)
            zoom = self._zooms.get(handle)
            if zoom is not None:
                _require_tolerance_zoom(original)
            rows, entries, surfaces = _tolerance_inputs(
                original, tolerances, table, table_surfaces
            )
            ops = _tolerance_operands(
                operands, _SENSITIVITY_MAX_OPERANDS, zoom, "tolerance_sensitivity"
            )
            _tolerance_compensator(compensator)
            seconds = _tolerance_seconds(max_seconds, _TOLERANCE_MAX_SECONDS)
            if top is not None:
                _layout_int("top", top, 1, _TOLERANCE_MAX)
            form = _tolerance_placement(original, rows, entries, surfaces)
            _refuse_folded(original)
            return {
                "handle": handle,
                **self._tolerance_run(
                    handle,
                    "tolerance_sensitivity",
                    original,
                    ops,
                    compensator,
                    seconds,
                    lambda optic, token, deadline, **zoomed: tolerance.run_sensitivity(
                        optic,
                        rows,
                        ops,
                        compensator,
                        table=entries,
                        table_surfaces=surfaces,
                        top=top,
                        cancel_token=token,
                        deadline=deadline,
                        clock=_ramp_clock,
                        **zoomed,
                    ),
                    zoom,
                    form,
                ),
            }

    def tolerance_monte_carlo(
        self,
        handle: str,
        operands: list[dict[str, Any]],
        tolerances: list[dict[str, Any]] | None = None,
        table: dict[str, Any] | None = None,
        table_surfaces: list[int] | None = None,
        trials: int = 200,
        seed: int = 1,
        sigma: int = 3,
        thresholds: list[float | None] | None = None,
        compensator: str = "quick_focus",
        max_seconds: float = 120,
        include_trials: bool = False,
    ) -> dict[str, Any]:
        """Draw every tolerance at once, trial after trial, and report the spread.

        Runs Optiland's Monte Carlo on a copy of the lens: each trial draws all
        tolerances from a normal distribution truncated at ``sigma`` standard
        deviations (so a limit is a 2 or 3 sigma bound) and evaluates the
        operands. The same ``seed`` gives the same trials. Nothing about the
        lens changes. A folded lens is refused. Every trial has all errors drawn
        for it, in whatever order they are given.

        On a zoom the lens is toleranced as one built lens: every tolerance acts
        with the same deviation at all positions, a gap that moves included. An
        operand row stands on every position, or on one with "position" (index,
        from 0). "quick_focus" refocuses each position by itself; "none" leaves
        the image plane where the design has it. A form error is sized over the
        largest beam of all positions. The time grows with the number of
        positions. A threshold holds at every position of its row, and the yield
        counts the lenses that are good at every position.

        Tolerance rows, operand rows, units and ``compensator`` are as in
        tolerance_sensitivity: ``{"type": name, "limit": x}`` or ``{"type":
        name, "minus": a, "plus": b}`` plus ``surface``, ``first``/``last``,
        ``axis`` or ``pivot`` as the type needs; ``{"type": "rms_wavefront"
        or "rms_spot_size", "Hx": x, "Hy": y}`` plus optional ``wavelength``
        (um, default the primary; "all", all wavelengths together).
        rms_wavefront is sampled by Gaussian quadrature, and
        ``num_rays``, the number of its pupil rings, is for rms_wavefront only; a
        spot uses a fixed pattern of rays (in one color a fixed even pattern of
        1024 rays).
        Labels start with the index of the row sent; two rows of one type and
        wavelength mode differ only in it. Operand values and thresholds are in
        mm for rms_spot_size and in waves for rms_wavefront (evaluate and grade
        give spots in um).

        Give ``tolerances`` (rows), ``table``, or both, as in
        tolerance_sensitivity. ``table`` maps a tolerance type to a number
        (symmetric), ``{"limit": x}`` or ``{"minus": a, "plus": b}``; Optiland
        places radius, fringes, conic, irregularity, surface_decenter and
        surface_tilt on every refracting or reflecting surface (radius and conic
        on curved ones only), thickness on every gap next to one except the gap
        in front of the image, element_decenter, element_tilt and element_roll
        on every run of surfaces with glass between them (a cemented group is
        one element), and index and abbe on every glass; decenters and tilts
        once for x and once for y. Fringes and radius describe the same error:
        a surface with both is refused. The image surface and the last gap are
        not in the table; add a row for them (a detector tilt is surface_tilt
        on the image surface). The object distance is not either: a thickness
        row on surface 0, for a near object.
        ``table_surfaces`` restricts the table to these surfaces; an element
        counts by its first surface. A row for a part the table also covers
        (same label) replaces the table's one. The list, rows first and then
        the rest of the table, holds 1 to 200 tolerances; ``sigma`` applies to
        all of them. A form error (fringes, irregularity) is sized over the beam
        traced on the surface.

        "quick_focus" refocuses the image to the smallest RMS spot of the
        on-axis field (0, 0) at the primary wavelength before each evaluation,
        also for an "all" operand.
        ``"wavelength": "all"`` is for both operand types.
        rms_wavefront has piston and tilt removed. With ``"wavelength": "all"``
        it is about the primary chief-ray image point, with a piston removed per
        wavelength and one tilt for all, weighted as the lens's wavelengths, as
        Zemax's RWCE with all wavelengths.
        On rms_spot_size it is the spot of all wavelengths about their common
        centroid with the lens's own color weights: it is grade's and evaluate's
        rms_spot_um (here in mm), so a threshold on it is grade's when the
        criteria file sets no other weights, and its label is
        "<index>: rms spot all"; a ray that fails only at the very edge of the
        pupil is not seen. It takes about three times as long as one color on a
        lens with three colors.
        Without "all" an operand is at one wavelength, a spot on 1024 even rays;
        rms_wavefront then does not see lateral color (a limit called
        polychromatic needs "all"), and grade's RMS spot is polychromatic, so a
        spot threshold on one color is not grade's.

        ``thresholds`` gives one upper limit per operand (null skips an
        operand); the yield is the fraction of trials at or under every given
        limit, and a trial with a non-finite value fails. Without thresholds
        the yield is null. A limit on one side of the picture only can read far
        too good for tilts and decenters: give every field off the axis on all
        four sides ([0, 1] also as [-1, 0], [0, -1] and [1, 0]; a corner in all
        four corners) with the same limit.

        STOP, a client cancel or ``max_seconds`` ends the run and keeps what is
        done; a person watching in the GUI can press STOP, and the run then ends
        with stop_reason ``cancelled``.
        After max_seconds, when trials are left, a ``time_limit`` warning says how
        much that is, what is missing, and which max_seconds would do or what
        shortens the call. Many tolerances on a zoom, above all with wavelength
        "all", need more than the default.

        Args:
            handle: The lens to tolerance.
            operands: 1 to 20 operand rows.
            tolerances: Tolerance rows, or null.
            table: Tolerance type to size, as above, or null.
            table_surfaces: Surface indices from 1 to the last before the
                image, or null for all; only with a table.
            trials: Number of trials, 1 to 2000.
            seed: Seed of the draws, an integer from 0.
            sigma: 2 or 3 standard deviations from the middle to each limit.
            thresholds: One finite upper limit or null per operand row, or null.
            compensator: "quick_focus" or "none".
            max_seconds: Wall-clock budget, 1 to 600.
            include_trials: Whether to return the row of every trial.

        Returns:
            handle, operands (labels; on a zoom "<index of the row sent>: <type>
            at <position name>"), on a zoom positions (the position of each
            operand), trials_requested, trials_run, seed,
            sigma, tolerances (tolerance, minus, plus, one per entry of the
            list), tolerances_total, stats (mean, std, min, max per operand),
            percentiles (p50, p90, p98 per operand), yield (thresholds, count,
            n, fraction, or null; on a zoom thresholds has one entry per operand
            and a trial counts when every limit holds at every position),
            compensator (column, min, max, mean, or null; on a zoom a list of
            those blocks, one per position in their order), nan_trials (trials
            in which an operand has no value, as a rule because a ray failed;
            the yield counts them as failed where that operand has a
            threshold, stats and percentiles leave them out, so with many of
            them p90 reads too good),
            stop_reason ("done", "cancelled" or "max_seconds"), run_time_s,
            when asked, trials, and
            ``warnings`` (empty; first a ``time_limit`` warning when max_seconds
            ended the run with trials left; then a ``one_side`` warning when
            tilts or decenters are toleranced, a limit is not asked for on every
            side of the picture and the yield is over 0; on a zoom with
            quick_focus a ``zoom_refocus`` warning; with fringes or
            irregularity a ``form_sizes`` warning when not every ray could be
            traced (on a zoom it names the positions); and one
            ``ray_aiming`` warning when a nominal value changes with rays aimed at
            the real stop or has none there; it is not looked at after STOP or
            max_seconds).
            A value that is not finite is null.

        Raises:
            ValueError: As tolerance_sensitivity, and ``[bad_input]`` or
                ``[out_of_range]`` for a trials, seed, sigma, thresholds or
                include_trials argument it refuses.
        """
        with self._exclusive():
            original = self._get(handle)
            _require_drawable_system(original)
            zoom = self._zooms.get(handle)
            if zoom is not None:
                _require_tolerance_zoom(original)
            rows, entries, surfaces = _tolerance_inputs(
                original, tolerances, table, table_surfaces
            )
            ops = _tolerance_operands(
                operands, _MONTE_CARLO_MAX_OPERANDS, zoom, "tolerance_monte_carlo"
            )
            count = _layout_int("trials", trials, 1, 2000)
            seed_value = _layout_int("seed", seed, 0, 2**63 - 1)
            sigma_value = _index("sigma", sigma)
            if sigma_value not in (2, 3):
                raise refuse(
                    Refusal.OUT_OF_RANGE, f"sigma must be 2 or 3, got {sigma_value}."
                )
            limits = _tolerance_thresholds(thresholds, len(operands))
            limits = _per_operand(limits, ops)
            if not isinstance(include_trials, bool):
                raise refuse(
                    Refusal.BAD_INPUT,
                    f"include_trials must be true or false, got {include_trials!r}.",
                )
            _tolerance_compensator(compensator)
            seconds = _tolerance_seconds(max_seconds, _MONTE_CARLO_MAX_SECONDS)
            form = _tolerance_placement(original, rows, entries, surfaces)
            _refuse_folded(original)
            _refuse_overwritten(original, rows, entries, surfaces)
            one_side = _one_side_warning(
                "tolerance_monte_carlo",
                ops,
                limits,
                {row["type"] for row in rows} | set(entries or ()),
                original.primary_wavelength,
            )
            return {
                "handle": handle,
                **self._tolerance_run(
                    handle,
                    "tolerance_monte_carlo",
                    original,
                    ops,
                    compensator,
                    seconds,
                    lambda optic, token, deadline, **zoomed: tolerance.run_monte_carlo(
                        optic,
                        rows,
                        ops,
                        count,
                        seed_value,
                        sigma_value,
                        limits,
                        compensator,
                        include_trials,
                        table=entries,
                        table_surfaces=surfaces,
                        cancel_token=token,
                        deadline=deadline,
                        clock=_ramp_clock,
                        **zoomed,
                    ),
                    zoom,
                    form,
                    one_side,
                ),
            }

    def tolerance_inverse(
        self,
        handle: str,
        operands: list[dict[str, Any]],
        max_change: list[float | None],
        tolerances: list[dict[str, Any]] | None = None,
        table: dict[str, Any] | None = None,
        table_surfaces: list[int] | None = None,
        compensator: str = "quick_focus",
        max_factor: float = 10,
        max_seconds: float = 60,
    ) -> dict[str, Any]:
        """Find the largest limits each tolerance may have.

        A runner of Optiland's inverse sensitivity on a copy of the lens. For
        each tolerance on its own and each side, it finds the deviation at which
        the first operand has changed by its ``max_change`` from the
        compensated nominal value; a change for the better counts too. The lens
        under the handle is not changed. A folded lens is refused.

        On a zoom the lens is toleranced as one built lens: every tolerance acts
        with the same deviation at all positions, a gap that moves included. An
        operand row stands on every position, or on one with "position" (index,
        from 0). "quick_focus" refocuses each position by itself; "none" leaves
        the image plane where the design has it. A form error is sized over the
        largest beam of all positions. The time grows with the number of
        positions. A max_change holds at every position of its row.

        The limits hold for ONE tolerance at a time: with all of them at these
        limits together the lens is far worse, so check the budget with
        tolerance_monte_carlo. The search tries the starting limit, then doubles
        it, then refines: it finds a crossing, it does not prove that every
        smaller deviation is fine. ``capped`` means no crossing at the steps
        tried up to ``max_factor`` times the start. ``quick_focus`` has no limit
        on its travel, and the travel is not reported here.

        ``tolerances``, ``table``, ``table_surfaces``, ``operands`` (here 1 to
        20) and ``compensator`` are as in tolerance_sensitivity, with 1 to 200
        tolerances; ``num_rays`` is for rms_wavefront operands only. Their limits
        are where the search starts: 0 must lie within them (minus <= 0 <= plus),
        and a side that is 0 starts from the other side's size. Labels start with
        the index of the row sent; two rows of one type and wavelength mode differ
        only in it. Operand values and max_change are in mm for rms_spot_size and
        in waves for rms_wavefront (evaluate and grade give spots in um).
        A form error (fringes, irregularity) is sized over the beam traced on
        the surface.

        ``"wavelength": "all"`` is for both operand types. On rms_spot_size it
        is the spot of all wavelengths about their common centroid with the
        lens's own color weights: it is grade's and evaluate's rms_spot_um (here
        in mm), so a threshold on it is grade's when the criteria file sets no
        other weights, and its label is "<index>: rms spot all"; a ray that fails
        only at the very edge of the pupil is not seen. It takes about three
        times as long as one color on a lens with three colors.
        Without "all" an operand is at one wavelength, a spot on 1024 even rays.

        STOP, a client cancel or ``max_seconds`` ends the run and keeps the
        tolerances done; with stop_reason ``cancelled``, do not restart it unless
        the person asks.
        After max_seconds a ``time_limit`` warning says how much that is, what is
        missing, and which max_seconds would do or what shortens the call. Many
        tolerances on a zoom, above all with wavelength "all", need more than the
        default.

        Args:
            handle: The lens to tolerance.
            operands: 1 to 20 operand rows.
            max_change: One entry per operand row: a number above 0, the absolute
                change allowed up or down from the nominal value, or null for an
                operand that is reported but does not limit. At least one number.
                The limits of tilts and decenters hold only for the sides of the
                picture asked for: give every field off the axis on all four
                sides ([0, 1] also as [-1, 0], [0, -1] and [1, 0]; a corner in
                all four corners) with the same max_change.
            tolerances: Tolerance rows, or null.
            table: Tolerance type to size, or null.
            table_surfaces: Surface indices from 1 to the last before the
                image, or null for all; only with a table.
            compensator: "quick_focus" or "none".
            max_factor: The search ends at this many times the starting limit;
                above 1, at most 100.
            max_seconds: Wall-clock budget, 1 to 300.

        Returns:
            handle, operands (labels; on a zoom "<index of the row sent>: <type>
            at <position name>"), on a zoom positions (the position of each
            operand), nominal (one value per operand, null when
            not finite; null as a whole when the run stopped before it),
            max_change (one per operand), max_factor, tolerances (tolerance,
            minus, plus, one per
            entry of the list), tolerances_total, tolerances_covered (rows
            returned, failed ones included), rows (tolerance, minus, plus,
            inverse_minus and inverse_plus (the signed limits found),
            limiting_minus and limiting_plus (index in operands, null when
            capped), capped_minus, capped_plus, reason (null when fine; a failed
            row has those six null and says why)), compensator, stop_reason
            ("done", "cancelled" or "max_seconds"), run_time_s and
            ``warnings`` (empty; first a ``time_limit`` warning when max_seconds
            ended the run; then a ``one_side`` warning when a max_change is not
            asked for on every side of the picture and a tilt or a decenter has
            limits; on a zoom with quick_focus a ``zoom_refocus``
            warning; with fringes or irregularity a ``form_sizes`` warning when
            not every ray could be traced (on a zoom it names the positions);
            and one
            ``ray_aiming`` warning when a nominal value changes with rays aimed at
            the real stop or has none there; it is not looked at after STOP or
            max_seconds).

        Raises:
            ValueError: As tolerance_sensitivity, ``[bad_input]`` or
                ``[out_of_range]`` for max_change, max_factor or limits that do
                not hold 0, and ``[optic_refused]`` when the nominal lens has no
                focus or a limiting operand of it is not finite.
        """
        with self._exclusive():
            original = self._get(handle)
            _require_drawable_system(original)
            zoom = self._zooms.get(handle)
            if zoom is not None:
                _require_tolerance_zoom(original)
            rows, entries, surfaces = _tolerance_inputs(
                original, tolerances, table, table_surfaces
            )
            _tolerance_around_zero(rows, entries)
            ops = _tolerance_operands(
                operands, _MONTE_CARLO_MAX_OPERANDS, zoom, "tolerance_inverse"
            )
            changes = _tolerance_max_change(max_change, len(operands))
            changes = _per_operand(changes, ops)
            factor = _tolerance_max_factor(max_factor)
            _tolerance_compensator(compensator)
            seconds = _tolerance_seconds(max_seconds, _TOLERANCE_MAX_SECONDS)
            form = _tolerance_placement(original, rows, entries, surfaces)
            _refuse_folded(original)
            one_side = _one_side_warning(
                "tolerance_inverse",
                ops,
                changes,
                {row["type"] for row in rows} | set(entries or ()),
                original.primary_wavelength,
            )
            return {
                "handle": handle,
                **self._tolerance_run(
                    handle,
                    "tolerance_inverse",
                    original,
                    ops,
                    compensator,
                    seconds,
                    lambda optic, token, deadline, **zoomed: tolerance.run_inverse(
                        optic,
                        rows,
                        ops,
                        changes,
                        compensator,
                        factor,
                        table=entries,
                        table_surfaces=surfaces,
                        cancel_token=token,
                        deadline=deadline,
                        clock=_ramp_clock,
                        **zoomed,
                    ),
                    zoom,
                    form,
                    one_side,
                ),
            }

    def _tolerance_run(
        self,
        handle: str,
        tool: str,
        original: Optic,
        ops: list[dict[str, Any]],
        compensator: str,
        seconds: float,
        run: Callable[..., dict[str, Any]],
        zoom: Zoom | None = None,
        form: list[int] | None = None,
        one_side: str | None = None,
    ) -> dict[str, Any]:
        """Run one tolerancing call on a copy of the lens, watched like optimize.

        The lens under the handle is never touched: the copy is made first,
        inside the refusal guard, then the token is armed on the watch link
        only when this is the outermost call, and the run's ``end`` event is
        sent from the ``finally`` so a raise does not leave the link armed.
        After that, for a run that finished within its budget and was not
        cancelled, the nominal values are compared with real ray aiming; after
        STOP or max_seconds nothing more is traced.

        Args:
            handle: The handle of the lens.
            tool: The tool's name, as the run events spell it.
            original: The lens under the handle.
            ops: The operands, as ``_tolerance_operands`` returned them.
            compensator: ``"none"`` or ``"quick_focus"``.
            seconds: The wall-clock budget.
            run: Called with the copy, the cancel token and the deadline, and on
                a zoom with ``positions``, the lenses of the positions (the copy
                first), and their ``names``; with ``form`` also with the
                ``sizes`` of the surfaces. It returns the result.
            zoom: The table of a zoom, which is read and not written; None for
                a plain lens.
            form: The surfaces with a fringes or irregularity tolerance. With
                any, the sizes are traced before the run is announced; the time
                of it is not counted in ``seconds``.
            one_side: The ``one_side`` warning, said when the result has
                something it concerns; None for none.

        Returns:
            What ``run`` returned, with ``warnings`` as its last key and without
            the ``sided_limits`` of an inverse search.
        """
        with _fail_as("tolerancing could not run on this lens"):
            optic = copy.deepcopy(original)
        zoomed: dict[str, Any] = {}
        if zoom is not None:
            with _zoom_errors():
                views = [
                    position_lens(optic, zoom, i) for i in range(1, len(zoom.names))
                ]
            zoomed = {"positions": [optic, *views], "names": zoom.names}
        short = None
        if form:
            zoomed["sizes"], short = _form_sizes(
                zoomed.get("positions", [optic]), zoomed.get("names"), form
            )
        token = _new_cancel_token()
        watching = self._watch_owner
        reason: str | None = None
        if watching:
            self._watch_run_lens(handle, tool)
            self._watch.arm(token)
        try:
            if watching:
                self._watch_run(tool, "start", None)
            with _fail_as("tolerancing could not run on this lens"):
                deadline = _ramp_clock() + seconds
                result = run(optic, token, deadline, **zoomed)
            reason = result["stop_reason"]
        finally:
            if watching:
                self._watch.disarm()
                self._watch_run(tool, "end", reason)
        warns = []
        note = _tolerance_limit_warning(tool, result, seconds)
        if note is not None:
            warns.append(note)
        # it concerns a yield over 0, or a tilt or decenter that has limits
        concerned = result.pop("sided_limits", False) or (
            result.get("yield") or {}
        ).get("fraction")
        if one_side is not None and concerned:
            warns.append(one_side)
        if zoom is not None and compensator == "quick_focus":
            warns.append(_ZOOM_REFOCUS)
        if short is not None:
            warns.append(short)
        # an inverse search can end "done" just past its deadline
        if reason == "done" and not token.cancelled and _ramp_clock() < deadline:
            warning = _tolerance_aiming_warning(original, ops, compensator, zoom)
            if warning is not None:
                warns.append(warning)
        result["warnings"] = warns
        return result


# The tolerancing tools: closed key sets and bounds. A row key maps one
# to one onto Optiland's add_tolerance, except ``surface``, which is its
# ``surface_number``.
_TOLERANCE_KEYS = frozenset(
    {"type", "limit", "minus", "plus", "surface", "first", "last", "pivot", "axis"}
)
_TOLERANCE_OPERAND_KEYS = frozenset({"type", "Hx", "Hy", "wavelength", "num_rays"})
_TOLERANCE_OPERAND_TYPES = ("rms_wavefront", "rms_spot_size")
# Said for every run of a zoom that refocuses, however it ends.
_ZOOM_REFOCUS = (
    "zoom_refocus: each position is refocused by itself in every trial. A camera "
    "whose image plane stays put while zooming cannot do that and is usually worse: "
    'call again with compensator "none". Tell the user.'
)
_TOLERANCE_COMPENSATORS = ("none", "quick_focus")
# Where two coordinates of a field agree, and where one counts as 0.
_SAME_FIELD = 1e-9
# The one_side warning of a tool: what is wrong, and the name of its limit.
_ONE_SIDE = {
    "tolerance_monte_carlo": (
        "the yield can be far too good: the limit is not asked for on every side "
        "of the picture. A tilt or a decenter makes one side worse, and that can "
        "be a side left out here; for one triplet, 80 % at the lens's own fields "
        "were about a third on all four sides.",
        "limit",
    ),
    "tolerance_inverse": (
        "the limits of a tilt or a decenter hold only for the sides of the picture "
        "asked for; another side can need limits several times smaller.",
        "max_change",
    ),
}
_TOLERANCE_AXIS_TYPES = frozenset(
    {"surface_decenter", "surface_tilt", "element_decenter", "element_tilt"}
)
_TOLERANCE_PIVOT_TYPES = frozenset({"element_tilt", "element_roll"})
# The most tolerances of one call. SensitivityAnalysis takes at most 6 operands
# (and 6 perturbations: design.tolerance runs blocks of them).
_TOLERANCE_MAX = 200
_SENSITIVITY_MAX_OPERANDS = 6
_MONTE_CARLO_MAX_OPERANDS = 20
# The largest max_seconds of one call.
_TOLERANCE_MAX_SECONDS = 300
_MONTE_CARLO_MAX_SECONDS = 600


def _refuse_folded(lens: Optic) -> None:
    """Refuse a folded lens: every tolerance operand is a spot or a wavefront."""
    note = fold_note(lens)
    if note is not None:
        raise refuse(Refusal.UNSUPPORTED_SYSTEM, note, fix=FOLD_FIX)


def _require_tolerance_zoom(lens: Optic) -> None:
    """Refuse a zoom that tolerancing does not take.

    Args:
        lens: The lens of position 0.

    Raises:
        ValueError: ``[unsupported_system]`` for a pickup or a solve, or for a
            folded lens.
    """
    if len(lens.pickups) or len(lens.solves):
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            "tolerancing a zoom does not work with a pickup or a solve.",
            fix="use a lens without pickups and solves",
        )
    _refuse_folded(lens)


def _per_operand(values: list[Any] | None, ops: list[dict[str, Any]]) -> Any:
    """Return one entry per operand from one entry per operand row sent.

    Args:
        values: One entry per row sent, or None.
        ops: The operands, as ``_tolerance_operands`` returned them; on a zoom
            each names in ``source`` the row it was made from.

    Returns:
        ``values`` itself for a plain lens or None; else, per operand, the entry
        of its row.
    """
    if values is None or "source" not in ops[0]:
        return values
    return [values[op["source"]] for op in ops]


def _one_side_warning(
    tool: str,
    ops: list[dict[str, Any]],
    limits: list[float | None] | None,
    types: set[str],
    primary: float,
) -> str | None:
    """Say when a limit does not count every side of the picture.

    A tilt or a decenter makes one side worse and the other better. The other
    sides of a field on an axis are the field turned by 90, 180 and 270 degrees;
    those of a field off both axes are the other three corners, or the three
    turned fields. A field off the axis of the lens that has a limit needs them
    among the rows with a limit of the same type, wavelength, num_rays and, on a
    zoom, position. Nothing is traced.

    Args:
        tool: ``"tolerance_monte_carlo"`` or ``"tolerance_inverse"``.
        ops: The operands, as ``_tolerance_operands`` returned them.
        limits: The limit or None per operand, or None for none at all.
        types: The tolerance types of the rows and of the table.
        primary: The primary wavelength in um.

    Returns:
        The ``one_side`` warning, whose example is the lacking field farthest
        from the axis, or None when no side is missing or no tolerance tilts or
        decenters.
    """
    if limits is None or not types & set(tolerance.SIDE_TYPES):
        return None

    def same(one: tuple[float, float], other: tuple[float, float]) -> bool:
        return all(abs(a - b) <= _SAME_FIELD for a, b in zip(one, other, strict=True))

    asked = []
    groups: dict[tuple[Any, ...], list[tuple[float, float]]] = {}
    for op, limit in zip(ops, limits, strict=True):
        if limit is None:
            continue
        wavelength = primary if op["wavelength"] is None else op["wavelength"]
        key = (op["type"], wavelength, op.get("num_rays"), op.get("position"))
        point = (op["Hx"], op["Hy"])
        groups.setdefault(key, []).append(point)
        asked.append((key, point))
    lacking = []
    for key, (x, y) in asked:
        on_x, on_y = abs(x) <= _SAME_FIELD, abs(y) <= _SAME_FIELD
        if on_x and on_y:
            continue
        sets = [[(-y, x), (-x, -y), (y, -x)]]
        if not (on_x or on_y):
            sets.insert(0, [(-x, y), (-x, -y), (x, -y)])
        missing = [
            [side for side in sides if not any(same(side, p) for p in groups[key])]
            for sides in sets
        ]
        if all(missing):
            lacking.append(((x, y), missing[0]))
    if not lacking:
        return None
    point, missing = max(
        lacking, key=lambda item: math.sqrt(item[0][0] ** 2 + item[0][1] ** 2)
    )
    # + 0.0 takes the sign off a zero
    shown = [f"[{x + 0.0:.10g}, {y + 0.0:.10g}]" for x, y in (point, *missing)]
    head, word = _ONE_SIDE[tool]
    return (
        f"one_side: {head} Give every field off the axis on all four sides with the "
        f"same {word}: for {shown[0]} also {', '.join(shown[1:])}. A call takes "
        f"{_MONTE_CARLO_MAX_OPERANDS} rows, on a zoom rows times positions; with "
        "too many, leave out fields near the axis, not sides. Tell the user."
    )


def _tolerance_limit_warning(
    tool: str, result: dict[str, Any], seconds: float
) -> str | None:
    """Say how much of a tolerance run that max_seconds ended is done.

    The pace is the run time over what is done, where a tolerance with one of its
    two limits evaluated counts half. The estimate is the time of the whole run at
    that pace, rounded up to 10 s. The advised max_seconds is that time, not the
    rounded one, times 1.25 (the first trials can be quicker than the rest),
    rounded up to 10 s, at most the largest. It is advised only when the estimate
    is up to the largest and the advised max_seconds is over the call's own.

    Args:
        tool: The tool's name.
        result: What the run returned.
        seconds: The max_seconds of the call.

    Returns:
        The ``time_limit`` warning, or None when max_seconds did not end the run
        or a Monte Carlo run has all its trials.
    """
    if result["stop_reason"] != "max_seconds":
        return None
    largest = _TOLERANCE_MAX_SECONDS
    if tool == "tolerance_monte_carlo":
        noun, largest = "trials", _MONTE_CARLO_MAX_SECONDS
        done, total = result["trials_run"], result["trials_requested"]
        if done == total:
            return None
        part = done
        means = "The stats, the percentiles and any yield are those of the trials done."
    else:
        noun = "tolerances"
        done, total = result["tolerances_covered"], result["tolerances_total"]
        if tool == "tolerance_sensitivity":
            part = len(result["rows"]) / 2
            means = (
                "rss and nominal are null, and what is missing can hold the "
                "largest change."
            )
            if done == total:
                means = "Every row is there, but rss and nominal are null."
        else:
            part = len(result["rows"])
            means = "The rest was not searched."
    shorten = f"A call takes less time with fewer {noun}, fewer operands or one color."
    spent = result["run_time_s"]
    whole = math.inf
    if part and spent is not None and spent > 0:
        whole = spent / part * total
    if not math.isfinite(whole):
        fix = f"max_seconds can be at most {largest}. {shorten}"
    else:
        estimate = max(10, 10 * math.ceil(whole / 10))
        fix = f"At this pace the whole run takes about {estimate} s"
        advised = max(10, 10 * math.ceil(min(1.25 * whole, largest) / 10))
        if estimate <= largest and advised > seconds:
            fix += f": call again with max_seconds {advised}."
        else:
            fix += f" and does not fit into the largest max_seconds, {largest}. "
            fix += shorten
    return (
        f"time_limit: max_seconds ended the run; {noun} done: {done} of {total}. "
        f"{means} {fix} Tell the user."
    )


def _tolerance_aiming_warning(
    original: Optic,
    ops: list[dict[str, Any]],
    compensator: str,
    zoom: Zoom | None = None,
) -> str | None:
    """Say when real ray aiming changes the nominal values of a tolerance run.

    With paraxial aiming the rays need not fill the stop. Each operand's nominal
    value is measured on a copy of the lens and on a copy with iterative aiming;
    a change over 5 % is said, the largest one, and the rows for which the
    second copy gave no value are named. There is no silence for
    diffraction-limited values: a toleranced lens is not diffraction limited.

    On a zoom the comparison is made position by position, each with its own two
    copies, and the largest change over all operands is the one told. A position
    whose first copy fails is passed over.

    Known limit: with paraxial aiming the pupil does not follow a decenter or
    tilt of a trial, also on a lens whose nominal values do not move.

    Args:
        original: The lens under the handle. It is neither changed nor traced.
        ops: The operands, as ``_tolerance_operands`` returned them.
        compensator: ``"none"`` or ``"quick_focus"``.
        zoom: The table of a zoom, None for a plain lens.

    Returns:
        The warning, or None for a lens that does not aim with the paraxial
        method or with nothing to say. It never raises: the results stand
        without it.
    """
    try:
        if original.ray_tracer.ray_aiming_config["mode"] != "paraxial":
            return None
        values: list[float | None] = [None] * len(ops)
        aimed_values: list[float | None] = [None] * len(ops)
        for index in [None] if zoom is None else range(len(zoom.names)):
            own = [k for k, op in enumerate(ops) if op.get("position") == index]
            if not own:
                continue
            rows = [ops[k] for k in own]
            build = (
                functools.partial(copy.deepcopy, original)
                if index is None
                else functools.partial(position_lens, original, zoom, index)
            )
            try:
                before = tolerance.nominal_values(build(), rows, compensator)
            except Exception:  # noqa: BLE001 - this position is passed over
                continue
            try:
                aimed = build()
                aimed.ray_tracer.set_aiming("iterative")
                after = tolerance.nominal_values(aimed, rows, compensator)
            except Exception:  # noqa: BLE001 - these are said not to be compared
                after = [None] * len(own)
            for k, value, other in zip(own, before, after, strict=True):
                values[k], aimed_values[k] = value, other
        largest: tuple[float, str] | None = None
        missing: list[str] = []
        for i, (op, value, after) in enumerate(
            zip(ops, values, aimed_values, strict=True)
        ):
            if value is None:
                continue
            at = "" if zoom is None else f", {zoom.names[op['position']]}"
            kind = op["type"]
            if kind == "rms_spot_size" and op.get("wavelength") == "all":
                kind += ", all colors"
            row = f"operands[{i}] ({kind} at {op['Hx']:.4g}, {op['Hy']:.4g}{at})"
            if after is None:
                missing.append(row)
                continue
            if value == 0 or abs(after - value) <= assess._MAX_AIMING_CHANGE * abs(
                value
            ):
                continue
            change = (after - value) / abs(value)
            if largest is not None and abs(change) <= abs(largest[0]):
                continue
            # Optiland's spot is in mm, its wavefront in waves
            spot = op["type"] == "rms_spot_size"
            scale, unit = (1000.0, "um") if spot else (1.0, "waves")
            largest = (
                change,
                f"the nominal {row} is {value * scale:.3g} {unit}, but "
                f"{after * scale:.3g} {unit} ({100.0 * change:+.0f} %) with rays "
                "aimed at the real stop instead of the paraxial pupil. The changes "
                "found here use the paraxial rays and can be too large or too small.",
            )
        if largest is None and not missing:
            return None
        parts = [] if largest is None else [largest[1]]
        if missing:
            listed = "; ".join(missing[: assess._MAX_NOT_COMPARED])
            if len(missing) > assess._MAX_NOT_COMPARED:
                listed += f"; and {len(missing) - assess._MAX_NOT_COMPARED} more"
            parts.append(f"Not compared, iterative aiming gave no value: {listed}.")
        parts.append(
            "For the real stop call set_system with only handle and ray_aiming "
            '"robust", then this tool again.'
        )
        parts.append("Tell the user.")
        return "ray_aiming: " + " ".join(parts)
    except Exception:  # noqa: BLE001 - a lost warning never fails the call
        return None


def _tolerance_list(name: str, value: Any, high: int) -> list[Any]:
    """Check that ``value`` is a list of 1 to ``high`` entries."""
    if not isinstance(value, list):
        raise refuse(Refusal.BAD_INPUT, f"{name} must be a list, got {value!r}.")
    if not 1 <= len(value) <= high:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"{name} must hold from 1 to {high} entries, got {len(value)}.",
        )
    return value


def _tolerance_keys(
    name: str, row: Any, allowed: frozenset[str], fix: str | None = None
) -> dict[str, Any]:
    """Check that ``row`` is a dict whose keys all belong to ``allowed``."""
    if not isinstance(row, dict):
        raise refuse(Refusal.BAD_INPUT, f"{name} must be an object, got {row!r}.")
    unknown = sorted(str(key) for key in row if key not in allowed)
    if unknown:
        raise refuse(
            Refusal.BAD_INPUT,
            f"{name} has unknown keys {unknown}; the keys are "
            f"{', '.join(sorted(allowed))}.",
            fix=fix,
        )
    return row


def _tolerance_limits(name: str, row: dict[str, Any]) -> dict[str, float]:
    """Return the limit keywords of a row or table entry: limit, or minus and plus."""
    paired = "minus" in row or "plus" in row
    if "limit" in row and paired:
        raise refuse(
            Refusal.BAD_INPUT, f"{name} gives limit and minus/plus; give one form."
        )
    if "limit" in row:
        return {"limit": _number(f"{name}.limit", row["limit"], positive=True)}
    if "minus" in row and "plus" in row:
        minus = _number(f"{name}.minus", row["minus"])
        plus = _number(f"{name}.plus", row["plus"])
        if minus >= plus:
            raise refuse(
                Refusal.OUT_OF_RANGE,
                f"{name}.minus ({minus}) must be less than plus ({plus}).",
            )
        return {"minus": minus, "plus": plus}
    raise refuse(
        Refusal.BAD_INPUT,
        f"{name} needs 'limit', or both 'minus' and 'plus'.",
    )


def _tolerance_table(value: Any) -> dict[str, dict[str, float]]:
    """Validate a tolerance table: each type to a number or a limit object."""
    if not isinstance(value, dict) or not value:
        raise refuse(
            Refusal.BAD_INPUT, f"table must be a non-empty object, got {value!r}."
        )
    out = {}
    for kind, entry in value.items():
        if not isinstance(kind, str):
            raise refuse(
                Refusal.BAD_INPUT, f"a table key must be a string, got {kind!r}."
            )
        _named("table tolerance type", kind, tuple(_TABLE_SCOPES))
        name = f"table.{kind}"
        if isinstance(entry, numbers.Real) and not isinstance(entry, bool):
            entry = {"limit": entry}
        elif not isinstance(entry, dict):
            raise refuse(
                Refusal.BAD_INPUT,
                f"{name} must be a number or an object, got {entry!r}.",
            )
        _tolerance_keys(name, entry, frozenset({"limit", "minus", "plus"}))
        out[kind] = _tolerance_limits(name, entry)
    return out


def _tolerance_inputs(
    lens: Optic, tolerances: Any, table: Any, table_surfaces: Any
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]] | None, list[int] | None]:
    """Validate the rows, the table and the surfaces of a tolerancing call."""
    if tolerances is None and table is None:
        raise refuse(Refusal.BAD_INPUT, "Give tolerances, table, or both.")
    rows = []
    if tolerances is not None:
        # with a table a longer list is counted after replacing, in the placement
        longer = isinstance(tolerances, list) and len(tolerances) > _TOLERANCE_MAX
        high = sys.maxsize if table is not None and longer else _TOLERANCE_MAX
        rows = [
            _tolerance_row(lens, i, row)
            for i, row in enumerate(_tolerance_list("tolerances", tolerances, high))
        ]
    if table is None:
        if table_surfaces is not None:
            raise refuse(Refusal.BAD_INPUT, "table_surfaces needs a table.")
        return rows, None, None
    entries = _tolerance_table(table)
    if table_surfaces is None:
        return rows, entries, None
    if not isinstance(table_surfaces, list) or not table_surfaces:
        raise refuse(
            Refusal.BAD_INPUT,
            f"table_surfaces must be a non-empty list, got {table_surfaces!r}.",
        )
    last = len(lens.surfaces) - 2
    surfaces = [
        _layout_int(f"table_surfaces[{i}]", item, 1, last)
        for i, item in enumerate(table_surfaces)
    ]
    return rows, entries, surfaces


def _tolerance_placement(
    original: Optic,
    rows: list[dict[str, Any]],
    table: dict[str, dict[str, float]] | None,
    table_surfaces: list[int] | None,
) -> list[int]:
    """Place a table on a copy of the lens and refuse what it comes to.

    It runs before the watch link is armed, so a refused call opens no run.
    Without a table nothing is built: the rows were counted as they are. No
    stored semi-aperture is read here: the sizes are traced afterwards.

    Args:
        original: The lens under the handle. It is not changed.
        rows: The validated tolerance rows.
        table: The validated table, or None.
        table_surfaces: The surfaces the table is restricted to, None for all.

    Returns:
        The surfaces on which a fringes or irregularity tolerance stands after
        replacing, ascending.

    Raises:
        ValueError: ``[out_of_range]`` for a table type that places nothing or
            too many tolerances; ``[optic_refused]`` when Optiland cannot place.
    """
    if table is None:
        return sorted(
            {r["surface_number"] for r in rows if r["type"] in tolerance.FORM_TYPES}
        )
    with _fail_as("tolerancing could not run on this lens"):
        lens = copy.deepcopy(original)
        for surface in lens.surfaces:
            surface.semi_aperture = 1.0
        total, empty, form = tolerance.place_tolerances(
            lens, rows, table, table_surfaces
        )
    if empty:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"table places nothing for {', '.join(empty)}. The last gap (in front "
            "of the image) is not in the table, and table_surfaces may leave no "
            "matching part.",
        )
    if total > _TOLERANCE_MAX:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"a call takes at most {_TOLERANCE_MAX} tolerances, got {total}.",
        )
    return form


def _refuse_overwritten(
    original: Optic,
    rows: list[dict[str, Any]],
    table: dict[str, dict[str, float]] | None,
    table_surfaces: list[int] | None,
) -> None:
    """Refuse a list in which one error would take another one away.

    It is for a run that builds all errors together, and comes after the other
    refusals of the call and before a run is opened.

    Args:
        original: The lens under the handle. It is not changed.
        rows: The validated tolerance rows.
        table: The validated table, or None.
        table_surfaces: The surfaces the table is restricted to, None for all.

    Raises:
        ValueError: ``[bad_input]`` naming the first two such errors and how many
            further errors clash; ``[optic_refused]`` when Optiland cannot
            place the table.
    """
    with _fail_as("tolerancing could not run on this lens"):
        lens = original
        if table is not None and {"radius", "fringes"} & set(table):
            lens = copy.deepcopy(original)
            for surface in lens.surfaces:
                surface.semi_aperture = 1.0
        clashes = tolerance.overwritten_errors(lens, rows, table, table_surfaces)
    if not clashes:
        return
    surface, errors = clashes[0]
    (first, one), (second, other) = errors[:2]
    # every error beyond the first of its clash is one too many; one is named
    rest = sum(len(found) - 1 for _, found in clashes) - 1
    more = f" ({rest} more such clash{'es' if rest > 1 else ''})" if rest else ""
    # rows come first in the list, so only the second can be the table's alone
    if second.startswith("table.") and not first.startswith("table."):
        fix = (
            f"take the one or the other out, or keep surface {surface} out of "
            "the table with table_surfaces"
        )
    else:
        fix = "take one out"
    raise refuse(
        Refusal.BAD_INPUT,
        f"{first} ({one}) and {second} ({other}) are two errors of surface "
        f"{surface}, and only one of them would be in a build{more}.",
        fix=fix,
    )


def _form_sizes(
    lenses: list[Optic], names: Sequence[str] | None, form: list[int]
) -> tuple[dict[int, float], str | None]:
    """Trace the sizes the form errors are made over.

    Args:
        lenses: The lens, or on a zoom the lenses of the positions. They are not
            changed.
        names: The names of the positions, None for a plain lens.
        form: The surfaces that carry a fringes or irregularity tolerance.

    Returns:
        The largest traced semi-diameter in mm per surface over the lenses, and
        the ``form_sizes`` warning when not every ray could be traced, else None.

    Raises:
        ValueError: ``[optic_refused]`` when no ray reaches a surface of
            ``form``, or a lens cannot be traced at all.
    """
    with _fail_as("tolerancing could not run on this lens"):
        traced = [design_verify.traced_semi_diameters(lens) for lens in lenses]
    sizes = design_verify.largest_semi_diameters(part[0] for part in traced)
    for surface in form:
        size = sizes.get(surface, 0.0)
        if not (math.isfinite(size) and size > 0):
            anywhere = "" if names is None else " at any position"
            raise refuse(
                Refusal.OPTIC_REFUSED,
                "a form tolerance needs the size of the beam on surface "
                f"{surface}, and no ray reaches it{anywhere}.",
                fix="leave out fringes and irregularity on that surface, or check "
                "the lens with check_lens",
            )
    if all(whole for _, whole in traced):
        return sizes, None
    at = ""
    if names is not None:
        short = [name for name, part in zip(names, traced, strict=True) if not part[1]]
        at = f" at {', '.join(short)}"
    return sizes, (
        f"form_sizes: not every ray could be traced{at}; a form error is sized "
        "over the rays that came through, which can be a smaller beam. Tell the "
        "user."
    )


def _tolerance_row(lens: Optic, position: int, row: Any) -> dict[str, Any]:
    """Validate one tolerance row and return its ``add_tolerance`` form."""
    name = f"tolerances[{position}]"
    row = _tolerance_keys(name, row, _TOLERANCE_KEYS)
    kind = row.get("type")
    if not isinstance(kind, str):
        raise refuse(Refusal.BAD_INPUT, f"{name} needs a string 'type', got {kind!r}.")
    _named("tolerance type", kind, tolerance_registry.names())
    out: dict[str, Any] = {"type": kind, **_tolerance_limits(name, row)}
    count = len(lens.surfaces)
    if kind.startswith("element_"):
        for key in ("first", "last"):
            if key not in row:
                raise refuse(Refusal.BAD_INPUT, f"{name} needs '{key}' for {kind}.")
        if "surface" in row:
            raise refuse(
                Refusal.BAD_INPUT, f"{name}: {kind} takes first and last, not surface."
            )
        first = _layout_int(f"{name}.first", row["first"], 0, count - 1)
        last = _layout_int(f"{name}.last", row["last"], 0, count - 1)
        if first > last:
            raise refuse(
                Refusal.OUT_OF_RANGE,
                f"{name}.first ({first}) must not exceed last ({last}).",
            )
        out["first"], out["last"] = first, last
    else:
        if "first" in row or "last" in row:
            raise refuse(
                Refusal.BAD_INPUT, f"{name}: {kind} takes surface, not first or last."
            )
        if "surface" not in row:
            raise refuse(Refusal.BAD_INPUT, f"{name} needs 'surface' for {kind}.")
        out["surface_number"] = _layout_int(
            f"{name}.surface", row["surface"], 0, count - 1
        )
    if kind in _TOLERANCE_AXIS_TYPES:
        if "axis" not in row:
            raise refuse(Refusal.BAD_INPUT, f"{name} needs 'axis' for {kind}.")
        axis = row["axis"]
        if not isinstance(axis, str):
            raise refuse(Refusal.BAD_INPUT, f"{name}.axis must be 'x' or 'y'.")
        _named("axis", axis, ("x", "y"))
        out["axis"] = axis
    elif "axis" in row:
        raise refuse(Refusal.BAD_INPUT, f"{name}: {kind} takes no axis.")
    if "pivot" in row:
        if kind not in _TOLERANCE_PIVOT_TYPES:
            raise refuse(Refusal.BAD_INPUT, f"{name}: {kind} takes no pivot.")
        out["pivot"] = _number(f"{name}.pivot", row["pivot"])
    return out


def _tolerance_around_zero(
    rows: list[dict[str, Any]], table: dict[str, dict[str, float]] | None
) -> None:
    """Check that 0 lies within every given pair of limits, for a search from 0."""
    named = [(f"tolerances[{i}]", row) for i, row in enumerate(rows)]
    named += [(f"table.{kind}", entry) for kind, entry in (table or {}).items()]
    for name, entry in named:
        if "minus" in entry and not entry["minus"] <= 0 <= entry["plus"]:
            raise refuse(
                Refusal.OUT_OF_RANGE,
                f"{name}: 0 must lie within the limits, got minus {entry['minus']} "
                f"and plus {entry['plus']}.",
            )


def _tolerance_finite(name: str, value: Any) -> float:
    """Return a finite number; anything else, NaN included, is ``[bad_input]``."""
    number = math.nan
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        with contextlib.suppress(OverflowError):
            number = float(value)
    if not math.isfinite(number):
        raise refuse(
            Refusal.BAD_INPUT, f"{name} must be a finite number, got {value!r:.40}."
        )
    return number


def _tolerance_max_change(value: Any, count: int) -> list[float | None]:
    """Validate the allowed changes: a number above 0 or None per operand."""
    if not isinstance(value, list) or len(value) != count:
        raise refuse(
            Refusal.BAD_INPUT,
            f"max_change must be a list with one entry per operand ({count}), "
            f"got {value!r:.80}.",
        )
    changes = []
    for i, item in enumerate(value):
        change = None
        if item is not None:
            change = _tolerance_finite(f"max_change[{i}]", item)
            if change <= 0:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"max_change[{i}] must be greater than 0, got {item!r}.",
                )
        changes.append(change)
    if all(change is None for change in changes):
        raise refuse(
            Refusal.BAD_INPUT, "max_change needs a number for at least one operand."
        )
    return changes


def _tolerance_max_factor(value: Any) -> float:
    """Validate ``max_factor``: above 1, at most 100."""
    factor = _tolerance_finite("max_factor", value)
    if not 1 < factor <= 100:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"max_factor must be above 1 and at most 100, got {value}.",
        )
    return factor


def _tolerance_compensator(value: Any) -> None:
    """Check that ``value`` names a compensator: a string, "none" or "quick_focus"."""
    if not isinstance(value, str):
        raise refuse(Refusal.BAD_INPUT, f"compensator must be a string, got {value!r}.")
    _named("compensator", value, _TOLERANCE_COMPENSATORS)


def _tolerance_wavelength(name: str, kind: str, value: Any) -> float | str:
    """Validate an operand's wavelength: um, or "all"."""
    if not isinstance(value, str):
        return _number(f"{name}.wavelength", value, positive=True)
    if value == "all":
        return value
    raise refuse(
        Refusal.BAD_INPUT,
        f'{name}.wavelength must be a number in um, or "all", got {value!r} on {kind}.',
    )


def _tolerance_operands(
    rows: Any, high: int, zoom: Zoom | None = None, tool: str = ""
) -> list[dict[str, Any]]:
    """Validate the operand rows of a tolerancing call.

    Args:
        rows: The ``operands`` argument.
        high: The most operands the tool takes.
        zoom: The table of a zoom, None for a plain lens.
        tool: The tool's name, for the refusal of too many on a zoom.

    Returns:
        One entry per operand. On a zoom a row is spread over its positions, in
        the order sent, the positions ascending, and each entry has ``position``
        and ``source``, the index of the row sent.

    Raises:
        ValueError: ``[bad_input]``, ``[unknown_name]`` or ``[out_of_range]``.
    """
    keys = _TOLERANCE_OPERAND_KEYS
    if zoom is not None:
        keys = keys | {"position"}
    out = []
    at: list[int | None] = []
    for i, row in enumerate(_tolerance_list("operands", rows, high)):
        name = f"operands[{i}]"
        unwanted = zoom is None and isinstance(row, dict) and "position" in row
        row = _tolerance_keys(
            name, row, keys, "position is for a zoom" if unwanted else None
        )
        position = row.get("position")
        if position is not None:
            position = _position_number(f"{name}.position", position, zoom)
        at.append(position)
        kind = row.get("type")
        if not isinstance(kind, str):
            raise refuse(
                Refusal.BAD_INPUT, f"{name} needs a string 'type', got {kind!r}."
            )
        _named("operand type", kind, _TOLERANCE_OPERAND_TYPES)
        if kind == "rms_spot_size" and "num_rays" in row:
            raise refuse(
                Refusal.BAD_INPUT,
                f"{name}.num_rays is for rms_wavefront; a spot uses a fixed "
                "pattern of rays",
                fix="leave num_rays out",
            )
        entry: dict[str, Any] = {"type": kind}
        for key in ("Hx", "Hy"):
            if key not in row:
                raise refuse(Refusal.BAD_INPUT, f"{name} needs '{key}'.")
            value = _number(f"{name}.{key}", row[key])
            if not -1 <= value <= 1:
                raise refuse(
                    Refusal.OUT_OF_RANGE,
                    f"{name}.{key} must be from -1 to 1, got {value}.",
                )
            entry[key] = value
        entry["wavelength"] = (
            _tolerance_wavelength(name, kind, row["wavelength"])
            if "wavelength" in row
            else None
        )
        if kind == "rms_wavefront":
            entry["num_rays"] = _layout_int(
                f"{name}.num_rays", row.get("num_rays", 6), 3, 32
            )
        out.append(entry)
    if zoom is None:
        return out
    positions = len(zoom.names)
    spread = [
        {**entry, "position": p, "source": source}
        for source, (entry, one) in enumerate(zip(out, at, strict=True))
        for p in (range(positions) if one is None else (one,))
    ]
    if len(spread) > high:
        sent = "1 row" if len(out) == 1 else f"{len(out)} rows"
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"{sent} on {positions} positions are {len(spread)} operands; {tool} "
            f"takes at most {high}: give rows a position",
        )
    return spread


def _tolerance_thresholds(value: Any, count: int) -> list[float | None] | None:
    """Validate the yield thresholds: one per operand, or None for none."""
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != count:
        raise refuse(
            Refusal.BAD_INPUT,
            f"thresholds must be a list with one entry per operand ({count}), "
            f"got {value!r}.",
        )
    return [
        None if item is None else _number(f"thresholds[{i}]", item)
        for i, item in enumerate(value)
    ]


def _tolerance_seconds(value: Any, high: int) -> float:
    """Validate a tolerancing time budget, 1 to ``high`` seconds."""
    seconds = _number("max_seconds", value)
    if not 1 <= seconds <= high:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"max_seconds must be from 1 to {high}, got {value}.",
        )
    return seconds


def _start_range(name: str, value: float, ends: tuple[float, float]) -> None:
    """Refuse a value the generator was not trained on, with the whole range."""
    if not ends[0] <= value <= ends[1]:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"{name} {value:g} is outside the range: {_START_RANGE_TEXT}.",
        )


def _start_count(name: str, value: Any, ends: tuple[int, int]) -> int:
    """Return ``value`` as an int within ``ends``, or raise a refusal."""
    number = _index(name, value)
    if not ends[0] <= number <= ends[1]:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"{name} must be from {ends[0]} to {ends[1]}, got {number}.",
        )
    return number


def _start_elements(value: Any) -> int | tuple[int, int] | None:
    """Check ``n_elements``; a list of two comes back as Optiland's tuple."""
    if value is None:
        return None
    pair = isinstance(value, list | tuple)
    if pair and len(value) != 2:
        raise refuse(
            Refusal.BAD_INPUT, f"n_elements must be [min, max], got {value!r}."
        )
    counts = [_index("n_elements", item) for item in (value if pair else [value])]
    for count in counts:
        _start_range("n_elements", count, _START_ELEMENTS)
    return tuple(counts) if pair else counts[0]


def _start_request(
    fno: Any,
    hfov: Any,
    efl: Any,
    n: Any,
    n_elements: Any,
    max_ttl: Any,
    min_bfd: Any,
    catalogs: Any,
    effort: Any,
    seed: Any,
) -> dict[str, Any]:
    """Check the arguments of starting_points; return those Optiland takes."""
    fno = _number("fno", fno, positive=True)
    hfov = _number("hfov", hfov, positive=True)
    efl = _number("efl", efl, positive=True)
    _start_range("fno", fno, _START_FNO)
    _start_range("hfov (half the field)", hfov, _START_HFOV)
    if max_ttl is not None:
        max_ttl = _number("max_ttl", max_ttl, positive=True)
    if min_bfd is not None:
        min_bfd = _number("min_bfd", min_bfd, positive=True)
    if catalogs is not None and not (
        isinstance(catalogs, list | tuple)
        and catalogs
        and all(isinstance(name, str) for name in catalogs)
    ):
        raise refuse(
            Refusal.BAD_INPUT,
            f"catalogs must be a list of catalog names, got {catalogs!r}.",
        )
    _named("effort", effort, _START_EFFORTS)
    return {
        "fno": fno,
        "hfov": hfov,
        "efl": efl,
        "n": _start_count("n", n, _START_N_RANGE),
        "n_elements": _start_elements(n_elements),
        "max_ttl": max_ttl,
        "min_bfd": min_bfd,
        "catalogs": None if catalogs is None else list(catalogs),
        "effort": effort,
        "seed": _start_count("seed", seed, _START_SEED_RANGE),
    }


def _why(exc: BaseException) -> str:
    """The text of an exception, or its type's name when it has none."""
    return str(exc).strip() or type(exc).__name__


def _start_broke(exc: BaseException, fix: str = _START_RETRY_FIX) -> ValueError:
    """The ``[optic_refused]`` refusal of an unexpected exception, with its type."""
    kind, text = type(exc).__name__, _why(exc)
    message = text if text == kind else f"{kind}: {text}"
    return refuse(Refusal.OPTIC_REFUSED, message, fix=fix)


def _start_refusal(exc: Exception, no_design: type[Exception]) -> ValueError:
    """The refusal for what Optiland's starting_points raised.

    protolens has no exception types of its own for its model files, so those
    are told by the type or by the words of the message.

    Args:
        exc: What the call raised.
        no_design: Optiland's ``StartingPointError``.

    Returns:
        The refusal, ready to raise.
    """
    text = _why(exc)
    if isinstance(exc, ImportError):
        return refuse(Refusal.NOT_INSTALLED, text)
    if isinstance(exc, no_design):
        return refuse(Refusal.NO_DESIGN, text)
    if (
        isinstance(exc, OSError | json.JSONDecodeError | UnicodeDecodeError)
        or "download" in text.lower()
        or (
            isinstance(exc, ValueError)
            and any(word in text for word in ("SHA256", "SHA-256", "bundle"))
        )
    ):
        return refuse(Refusal.MISSING_DATA, text, fix=_MODEL_FILES_FIX)
    if isinstance(exc, ValueError):
        return refuse(Refusal.BAD_INPUT, text)
    return _start_broke(exc)


def _generate_starts(request: dict[str, Any]) -> tuple[Any, list[str]]:
    """Ask Optiland for starting points, its failures turned into refusals.

    Args:
        request: The keyword arguments of ``optiland.design.starting_points``.

    Returns:
        Its ``StartingPoints``, and the warnings: its own and then the
        ``UserWarning`` texts not already among them.

    Raises:
        ValueError: The refusal of an import or a call that failed.
    """
    try:
        import optiland.design
    except ImportError as exc:
        raise refuse(Refusal.NOT_INSTALLED, _why(exc)) from exc
    except Exception as exc:
        fix = "reinstall the package the message names and restart the server"
        raise _start_broke(exc, fix) from exc
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            points = optiland.design.starting_points(**request)
    except Exception as exc:
        raise _start_refusal(exc, optiland.design.StartingPointError) from exc
    said = list(points.warnings)
    for record in caught:
        text = str(record.message)
        if issubclass(record.category, UserWarning) and text not in said:
            said.append(text)
    return points, said


def _start_asked(specs: dict[str, Any]) -> dict[str, Any]:
    """Optiland's ``specs`` without ``device``, the full field beside ``hfov``."""
    asked: dict[str, Any] = {}
    for key, value in specs.items():
        if key != "device":
            asked[key] = value
        if key == "hfov":
            asked["full_field_deg"] = 2 * value
    return asked


def _flatten_iris(lens: Optic) -> None:
    """Make a stop that stands free in air flat, as a real iris is."""
    if not _has_stop(lens):
        return
    stop = lens.surfaces.stop_index
    if not 0 < stop < len(lens.surfaces) - 1:
        return
    surface = lens.surfaces[stop]
    # any wavelength: the air _is_air accepts has the same index at all of them
    free = all(
        design_verify._is_air(material, 0.55)
        for material in (surface.material_pre, surface.material_post)
    )
    if free and math.isfinite(_scalar(surface.geometry.radius)):
        lens.updater.set_radius(be.inf, stop)


def _start_candidate(point: Any, handle: str, report: dict[str, Any]) -> dict[str, Any]:
    """The entry of one candidate of starting_points."""
    return {
        "rank": point.rank,
        "handle": handle,
        "verdict": report["verdict"],
        "why": report["why"],
        "warnings": report["warnings"],
        "n_elements": int(point.n_elements),
        "glasses": list(point.glasses),
        "metrics": {k: _finite_or_none(v) for k, v in point.metrics.items()},
        "flags": [k for k, on in point.flags.items() if on and k != "valid"],
    }


def _locked_parent_method(name: str) -> Callable[..., Any]:
    """Build the ``DesignSession`` override of one inherited tool.

    The parent's method runs its whole body inside
    :meth:`DesignSession._exclusive`, so a direct (non-MCP) caller is
    protected like a tool call is. The method is looked up on ``LensSession``
    when a call runs, not when the class was built, so a test can slow the
    parent's body to watch two tools contend for the lock. The one call of the
    locked block goes through :meth:`DesignSession._watch_invoke`, which is
    what offers the three inherited tools their ``call`` event on the watch
    link.

    Args:
        name: The inherited method's name, one of ``_INHERITED``.

    Returns:
        A function to set on ``DesignSession`` under that name.
    """
    parent = getattr(LensSession, name)

    @functools.wraps(parent)
    def wrapper(self: DesignSession, *args: Any, **kwargs: Any) -> Any:
        with self._exclusive():
            run = functools.partial(getattr(LensSession, name), self, *args, **kwargs)
            return self._watch_invoke(name, run)

    return wrapper


def _watched_tool(name: str, tool: Callable[..., Any]) -> Callable[..., Any]:
    """Build the watch-publishing wrapper of one design tool.

    The wrapper adds nothing the tool did not already do to the lens: it
    enters the same lock, gives :meth:`DesignSession._watch_invoke` the body,
    and lets that publish the events. ``functools.wraps`` carries the session
    method's docstring and ``__wrapped__`` over, so the MCP description and
    the derived schema stay exactly what the unwrapped method gives.

    Args:
        name: The tool's name, as the events spell it.
        tool: The function defined in the ``DesignSession`` class body.

    Returns:
        A function to set on ``DesignSession`` under ``name``.
    """

    @functools.wraps(tool)
    def wrapper(self: DesignSession, *args: Any, **kwargs: Any) -> Any:
        with self._exclusive():
            run = functools.partial(tool, self, *args, **kwargs)
            return self._watch_invoke(name, run)

    return wrapper


for _name in _INHERITED:
    setattr(DesignSession, _name, _locked_parent_method(_name))

# Every public method of the class is a tool, and every tool is watched. The
# three inherited ones are left to the closure above, whose wrapper the
# concurrency tests pin to its very code object, and the teardown is no tool
# at all and must not publish a call of its own.
for _name, _tool in list(vars(DesignSession).items()):
    if (
        not _name.startswith("_")
        and _name not in _WATCH_UNWRAPPED
        and _name not in _INHERITED
        and inspect.isfunction(_tool)
    ):
        setattr(DesignSession, _name, _watched_tool(_name, _tool))
