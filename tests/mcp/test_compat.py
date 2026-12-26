"""Tests for ``optivibe_optiland._compat`` against the private upstream helpers.

Each case compares our re-implementation with the private Optiland function it
mirrors (the tests may import the private names; the source may not). The
result is rendered through ``json.dumps`` so the comparison is type-aware
(``True``, ``1`` and ``1.0`` differ), and an exception counts as equal only
when both sides raise the same type with the same message.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from optiland._suggest import did_you_mean as upstream_did_you_mean
from optiland.mcp.tools import _json_safe as upstream_json_safe
from optivibe_optiland._compat import did_you_mean, json_safe


def _outcome(func, value):
    """Return a comparable rendering of ``func(value)``.

    Either the JSON of the result, or the type and message of the exception it
    raises, so a wrong return and a wrong exception can both fail the test.
    """
    try:
        result = func(value)
    except Exception as exc:
        return ("raised", type(exc).__name__, str(exc))
    return ("ok", json.dumps(result, allow_nan=False, sort_keys=True))


JSON_CASES = [
    None,
    True,
    42,
    "N-BK7",
    3.5,
    float("nan"),
    float("inf"),
    -float("inf"),
    np.float64("nan"),
    np.float32("inf"),
    np.array([1.0, 2.0, np.nan]),
    np.array(3.5),
    np.int64(5),
    {1: "a", 2.5: np.float64(4.0), "4": (5, np.int64(6))},
    (1, 2.5, (3, "four", None)),
    [1, True, None, 2.0, float("inf")],
    Path("lenses/cooke.triplet.json"),
    np.True_,
    complex(1, 2),
    np.complex128(1),
]

if importlib.util.find_spec("torch"):
    import torch

    JSON_CASES += [
        torch.tensor([1.0, 2.0], requires_grad=True),
        torch.tensor(3.0, requires_grad=True),
    ]


@pytest.mark.parametrize("value", JSON_CASES)
def test_json_safe_matches_upstream(value):
    assert _outcome(json_safe, value) == _outcome(upstream_json_safe, value)


def test_json_safe_nonfinite_and_containers():
    # Spot-check the documented spellings, not just agreement with upstream.
    assert json_safe(float("nan")) == "NaN"
    assert json_safe(float("inf")) == "Infinity"
    assert json_safe(-float("inf")) == "-Infinity"
    assert json_safe(np.array([np.inf, -np.inf])) == ["Infinity", "-Infinity"]
    # a 0-d int array .tolist()s to the scalar 3, not to [3]
    assert json_safe({1: (2.0, np.array(3))}) == {"1": [2.0, 3]}


DYM_CASES = [
    ("NSF11", ["N-SF11", "N-SF10", "N-BK7"]),  # the upstream docstring example
    ("EPD", ["EPD", "imageFNO", "objectNA"]),  # exact match
    ("epd", ["EPD", "imageFNO"]),  # case-insensitive fallback
    ("zzzz", ["EPD", "imageFNO"]),  # nothing close
    ("anything", []),  # empty pool
    ("x", ()),  # empty tuple pool
    ("CookeTriplet", ["CookeTriplet", "DoubleGauss"]),  # exact, short pool
    ("c", [f"c{i}" for i in range(20)]),  # more candidates than n
    ("1", [1, 2, 3]),  # non-string pool entries
    (5, ["a", "b"]),  # non-string value
    (None, ["a", "b"]),  # None value
]


@pytest.mark.parametrize(("name", "pool"), DYM_CASES)
def test_did_you_mean_matches_upstream(name, pool):
    assert did_you_mean(name, pool) == upstream_did_you_mean(name, pool)


def test_did_you_mean_format():
    assert (
        did_you_mean("NSF11", ["N-SF11", "N-SF10", "N-BK7"])
        == " Did you mean: N-SF11, N-SF10?"
    )
    assert did_you_mean("zzzz", ["EPD", "imageFNO"]) == ""
    assert did_you_mean("anything", []) == ""


def test_compat_helpers_are_not_aliases_of_the_upstream_names():
    assert json_safe is not upstream_json_safe
    assert did_you_mean is not upstream_did_you_mean
