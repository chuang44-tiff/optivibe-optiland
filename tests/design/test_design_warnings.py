"""The numba warning is silenced inside the helpers only, never process-wide."""

from __future__ import annotations

import importlib
import sys
import warnings

import pytest
from numba.core.errors import NumbaIRAssumptionWarning
from optiland import operand_registry

from optivibe_optiland.design.result import numpy_backend


def test_importing_the_helpers_adds_no_global_filter():
    names = [k for k in sys.modules if k.split(".")[0] == "optivibe_optiland"]
    saved = {k: sys.modules[k] for k in names}
    # the fresh import registers its operands again: give back the old functions
    operands = dict(operand_registry._registry)
    try:
        for k in names:
            del sys.modules[k]
        with warnings.catch_warnings():
            warnings.resetwarnings()
            before = list(warnings.filters)
            importlib.import_module("optivibe_optiland.design")
            assert warnings.filters == before
    finally:
        for k in [k for k in sys.modules if k.split(".")[0] == "optivibe_optiland"]:
            del sys.modules[k]
        sys.modules.update(saved)
        operand_registry._registry.clear()
        operand_registry._registry.update(operands)


def test_numba_warning_is_silenced_inside_the_block_only():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with numpy_backend():
            warnings.warn("ignored", NumbaIRAssumptionWarning, stacklevel=1)
        with pytest.raises(NumbaIRAssumptionWarning):
            warnings.warn("loud", NumbaIRAssumptionWarning, stacklevel=1)
