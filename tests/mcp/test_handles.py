"""A loaded lens never takes the handle of another.

Optiland's next ``load_lens`` numbers its lenses with a counter of its own and
keeps a limited number of them. ``numbers_its_own`` stands in for it, so these
tests say the same on the pinned version.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mcp")

from optiland.mcp.tools import LensSession  # noqa: E402

from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

_LOAD = LensSession.load_lens
_LIMIT = 3
# the surfaces of CookeTriplet, DoubleGauss and TelescopeDoublet
_COOKE, _GAUSS, _DOUBLET = 8, 13, 6


@pytest.fixture
def session(tmp_path):
    made = DesignSession(tmp_path)
    for sample, name in (("DoubleGauss", "a.json"), ("TelescopeDoublet", "b.zmx")):
        made.save_lens(made.load_lens(sample=sample)["handle"], name)
    made.close()
    made = DesignSession(tmp_path)
    yield made
    made.close()


@pytest.fixture
def numbers_its_own(monkeypatch):
    """Optiland's ``load_lens`` with its own counter and its limit."""
    given = []

    def load_lens(self, path=None, sample=None):
        other = LensSession(self.root)
        lens = other._lenses[_LOAD(other, path=path, sample=sample)["handle"]]
        if len(self._lenses) >= _LIMIT:
            raise ValueError("Too many lenses; free some with close_lens(handle).")
        given.append(lens)
        handle = f"lens-{len(given)}"
        self._lenses[handle] = lens
        return {"handle": handle, "num_surfaces": len(lens.surfaces)}

    monkeypatch.setattr(LensSession, "load_lens", load_lens)


def test_each_lens_keeps_its_handle(session, numbers_its_own):
    kept = {}

    def take(result):
        kept[result["handle"]] = session._lenses[result["handle"]]

    take(session.load_lens(sample="CookeTriplet"))
    take(session.copy_lens("lens-1"))
    take(session.load_lens(path="a.json"))
    take(session.new_lens())
    take(session.load_lens(path="b.zmx"))

    names = [f"lens-{n}" for n in range(1, 6)]
    assert list(kept) == names
    assert list(session._lenses) == names
    assert all(session._lenses[name] is kept[name] for name in names)
    counts = [len(session._lenses[name].surfaces) for name in names]
    assert counts == [_COOKE, _COOKE, _GAUSS, 2, _DOUBLET]


def test_optilands_limit_is_not_ours(session, numbers_its_own):
    handles = [session.load_lens(sample="CookeTriplet")["handle"] for _ in range(5)]
    assert handles == [f"lens-{n}" for n in range(1, 6)]
    assert list(session._lenses) == handles


@pytest.mark.parametrize(
    ("asked", "error", "says"),
    [
        ({"path": "empty.json"}, KeyError, "aperture"),
        ({"path": "broken.zmx"}, ValueError, "Failed to read Zemax file"),
        ({}, ValueError, "Give exactly one of 'path' or 'sample'"),
    ],
)
def test_a_failed_load_leaves_the_lenses(session, tmp_path, asked, error, says):
    (tmp_path / "empty.json").write_text("{}", encoding="utf-8")
    (tmp_path / "broken.zmx").write_text("garbage\n", encoding="utf-8")
    session.load_lens(sample="CookeTriplet")
    session.new_lens()
    before = list(session._lenses.items())

    with pytest.raises(error, match=says):
        session.load_lens(**asked)

    assert list(session._lenses.items()) == before
    assert session.load_lens(sample="CookeTriplet")["handle"] == "lens-3"


def test_an_interrupted_load_leaves_the_lenses(session, monkeypatch):
    session.load_lens(sample="CookeTriplet")
    before = list(session._lenses.items())

    def interrupted(self, path=None, sample=None):
        monkeypatch.setattr(LensSession, "load_lens", _LOAD)
        raise KeyboardInterrupt

    monkeypatch.setattr(LensSession, "load_lens", interrupted)
    with pytest.raises(KeyboardInterrupt):
        session.load_lens(sample="CookeTriplet")

    assert list(session._lenses.items()) == before
    assert session.load_lens(sample="CookeTriplet")["handle"] == "lens-2"


@pytest.mark.parametrize(
    ("asked", "surfaces"),
    [
        ({"sample": "CookeTriplet"}, _COOKE),
        ({"path": "a.json"}, _GAUSS),
        ({"path": "b.zmx"}, _DOUBLET),
    ],
)
def test_the_answer_of_load_lens_is_unchanged(session, asked, surfaces):
    result = session.load_lens(**asked)
    assert set(result) == {"handle", "num_surfaces", "warnings"}
    assert result["handle"] == "lens-1"
    assert result["num_surfaces"] == surfaces
    assert len(session._lenses["lens-1"].surfaces) == surfaces
