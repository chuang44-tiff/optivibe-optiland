"""Re-implementations of two private Optiland helpers used by this package.

This package imports no private (``_name``) Optiland symbol, so
the two helpers ``DesignSession`` needs are ported here instead: ``json_safe``
mirrors the JSON helper of Optiland's MCP tools module and ``did_you_mean``
mirrors Optiland's suggest helper (credit: Optiland, ``optiland/mcp/tools.py``
and ``optiland/_suggest.py``, optiland/optiland 144468dc). Every positional
call therefore returns exactly what upstream returns, including the
``TypeError`` raised on a value the upstream backend converter rejects, such
as a ``Path``. Only the parameter names of ``did_you_mean`` (``name``,
``pool``) are this repo's; upstream's keyword spellings are not part of the
contract.
"""

from __future__ import annotations

import difflib
import math
from typing import TYPE_CHECKING, Any

import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Iterable


def json_safe(value: Any) -> Any:
    """Convert nested backend values to strict JSON types.

    Port of the JSON helper of Optiland's MCP tools module.

    Args:
        value: A container, scalar, array or tensor.

    Returns:
        The same data as dicts, lists, strings, numbers and None. NaN and
        infinity become the strings "NaN", "Infinity" and "-Infinity", since
        an infinite radius or thickness is meaningful.
    """
    if value is None or isinstance(value, bool | str | int):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(item) for item in value]
    if not isinstance(value, float):
        return json_safe(be.to_numpy(value).tolist())
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return float(value)


def json_restore(value: Any) -> Any:
    """Undo :func:`json_safe` on parsed JSON: the three tokens become floats.

    Args:
        value: Parsed JSON.

    Returns:
        The same dicts and lists, with "NaN", "Infinity" and "-Infinity"
        turned back into floats. Every other value is returned as it is.
    """
    if isinstance(value, dict):
        return {key: json_restore(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_restore(item) for item in value]
    if isinstance(value, str) and value in ("NaN", "Infinity", "-Infinity"):
        return float(value)
    return value


def did_you_mean(name: str, pool: Iterable[str], n: int = 3) -> str:
    """Suggest close matches for a misspelled string-keyed lookup.

    Port of Optiland's suggest helper.

    Args:
        name: The value the caller supplied that was not found.
        pool: The valid values it could have meant.
        n: Maximum number of suggestions to include.

    Returns:
        A string of the form ``" Did you mean: N-SF11, N-SF10?"``, or an
        empty string if nothing is close enough to suggest.
    """
    if not isinstance(name, str):
        return ""
    candidates = [str(c) for c in pool]
    matches = difflib.get_close_matches(name, candidates, n=n, cutoff=0.6)
    if not matches:
        # Fall back to a case-insensitive pass, which catches the common
        # "epd" vs. "EPD" mistake that difflib scores below the cutoff.
        lowered = {c.lower(): c for c in candidates}
        ci = difflib.get_close_matches(name.lower(), list(lowered), n=n, cutoff=0.6)
        matches = [lowered[m] for m in ci]
    if not matches:
        return ""
    return f" Did you mean: {', '.join(matches)}?"
