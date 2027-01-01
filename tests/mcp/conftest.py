"""Fixtures shared by the tests of the server's tools."""

from __future__ import annotations

import pytest


@pytest.fixture
def first_pass_alone(monkeypatch):
    """``optimize`` without its second pass."""
    from optivibe_optiland import session as ses

    # these tests are about the first pass; the second has test_second_pass.py
    monkeypatch.setattr(ses, "_second_budget", lambda *args, **kwargs: None)
