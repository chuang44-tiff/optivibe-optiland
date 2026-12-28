"""``load_lens`` and ``save_lens`` say what a .zmx file loses.

Loading a .zmx returns what Optiland said while reading it, such as a glass it
replaced with a model glass. Saving a .zmx says that the file does not carry the
lens's ray aiming. The .zmx files are written by ``save_lens`` and their ``GLAS``
lines rewritten; faked loaders and writers stand in where no file gives the case.
A file with a glass that Optiland does not have is refused with the names of
such glasses and the way to give them.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import re
import warnings

import pytest

pytest.importorskip("mcp")

from optiland import fileio, samples  # noqa: E402
from optiland.fileio import optiland_handler  # noqa: E402
from optiland.fileio.codev.reader.converter import (  # noqa: E402
    CodeVToOpticConverter,
)
from optiland.fileio.oslo.reader.converter import (  # noqa: E402
    OsloToOpticConverter,
)
from optiland.fileio.zemax.reader.converter import (  # noqa: E402
    ZemaxToOpticConverter,
)
from optiland.materials import Material  # noqa: E402
from optiland.materials.warnings import OptilandMaterialWarning  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.session import _AIMING_ON, DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

MADE_UP = ("CAF2", "XX2", "XX3")


@pytest.fixture(autouse=True)
def no_agf_folders(monkeypatch):
    """The person's own glass folders have no say here."""
    monkeypatch.delenv("OPTILAND_AGF_PATH", raising=False)


@pytest.fixture
def session(tmp_path):
    made = DesignSession(tmp_path)
    yield made
    made.close()


def _rest(warns: list[str]) -> list[str]:
    """The warnings after the one for the aiming load_lens turns on, a .zmx
    carrying none."""
    assert warns[0] == _AIMING_ON
    return warns[1:]


def _aim_text(mode: str) -> str:
    return (
        "ray_aiming: the zemax file does not carry this lens's ray aiming "
        f'("{mode}").'
    )


def _replaced_glasses(session, tmp_path, name: str = "b.zmx") -> list[str]:
    """Write a .zmx with three glasses in no catalog; return Optiland's texts."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.save_lens(handle, "a.zmx")
    names = iter(MADE_UP)
    texts = []
    lines = (tmp_path / "a.zmx").read_bytes().decode("utf-16").splitlines(True)
    surface = None
    for i, line in enumerate(lines):
        tokens = line.split()
        if tokens[:1] == ["SURF"]:
            surface = int(tokens[1])
        if tokens[:1] != ["GLAS"]:
            continue
        glass = next(names)
        lines[i] = re.sub(r"(GLAS\s+)\S+", lambda m, g=glass: m[1] + g, line)
        texts.append(
            f"Surface {surface}: glass {glass} is not in the GCAT catalogs "
            f"['hikari', 'schott']; modelled from nd = {float(tokens[4])}, "
            f"vd = {float(tokens[5])}."
        )
    assert len(texts) == len(MADE_UP)
    (tmp_path / name).write_bytes("".join(lines).encode("utf-16"))
    return texts


def _fake_zmx_loader(monkeypatch, said, *, lens=CookeTriplet, fail=None) -> None:
    """Make the .zmx loader raise the ``(category, text)`` warnings in ``said``."""

    def read(converter, source):
        for category, text in said:
            warnings.warn(text, category, stacklevel=1)
        if fail is not None:
            raise fail
        return lens()

    monkeypatch.setattr(ZemaxToOpticConverter, "read", read)


def _file(tmp_path, name: str) -> str:
    """An empty file for a faked loader: only its name is looked at."""
    (tmp_path / name).write_bytes(b"")
    return name


def test_replaced_glasses_are_returned_in_surface_order(session, tmp_path):
    texts = _replaced_glasses(session, tmp_path)
    result = session.load_lens(path="b.zmx")
    assert _rest(result["warnings"]) == texts
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("action", ["default", "ignore", "error"])
def test_every_load_returns_them_whatever_the_callers_filter(session, tmp_path, action):
    texts = _replaced_glasses(session, tmp_path)
    assert _rest(session.load_lens(path="b.zmx")["warnings"]) == texts
    with warnings.catch_warnings():
        warnings.simplefilter(action)
        assert _rest(session.load_lens(path="b.zmx")["warnings"]) == texts


def test_a_repeated_text_is_given_once_at_its_first_place(
    session, tmp_path, monkeypatch
):
    said = [(UserWarning, text) for text in ("A", "A", "B", "A")]
    _fake_zmx_loader(monkeypatch, said)
    result = session.load_lens(path=_file(tmp_path, "a.zmx"))
    assert _rest(result["warnings"]) == ["A", "B"]


def test_optilands_texts_come_before_the_loose_glass_ones(
    session, tmp_path, monkeypatch
):
    def loose_lens():
        lens = CookeTriplet()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lens.surfaces[1].material_post = Material("n-bk")
        return lens

    _fake_zmx_loader(monkeypatch, [(UserWarning, "said")], lens=loose_lens)
    warns = _rest(session.load_lens(path=_file(tmp_path, "a.zmx"))["warnings"])
    assert len(warns) == 2
    assert warns[0] == "said"
    assert warns[1].startswith('loose_glass: surface 1: "n-bk"')


def test_only_user_warnings_are_returned(session, tmp_path, monkeypatch):
    class OwnDeprecation(DeprecationWarning):
        pass

    class OwnPending(PendingDeprecationWarning):
        pass

    dropped = [
        DeprecationWarning,
        PendingDeprecationWarning,
        OwnDeprecation,
        OwnPending,
        ResourceWarning,
        RuntimeWarning,
    ]
    said = [(category, category.__name__) for category in dropped]
    said += [(UserWarning, "user"), (OptilandMaterialWarning, "material")]
    _fake_zmx_loader(monkeypatch, said)
    result = session.load_lens(path=_file(tmp_path, "a.zmx"))
    assert _rest(result["warnings"]) == ["user", "material"]


def test_no_text_is_cut_or_capped(session, tmp_path, monkeypatch):
    texts = ["x" * 500, *(f"text {i}" for i in range(44))]
    _fake_zmx_loader(monkeypatch, [(UserWarning, text) for text in texts])
    result = session.load_lens(path=_file(tmp_path, "a.zmx"))
    assert _rest(result["warnings"]) == texts


def test_an_upper_case_suffix_records(session, tmp_path, monkeypatch):
    _fake_zmx_loader(monkeypatch, [(UserWarning, "said")])
    result = session.load_lens(path=_file(tmp_path, "A.ZMX"))
    assert _rest(result["warnings"]) == ["said"]


def test_another_file_type_keeps_its_warnings_where_they_were(
    session, tmp_path, monkeypatch
):
    def load(cls, filepath):
        warnings.warn("from json", UserWarning, stacklevel=1)
        return CookeTriplet()

    monkeypatch.setattr(optiland_handler, "load_obj_from_json", load)
    path = _file(tmp_path, "a.json")
    with pytest.warns(UserWarning, match="from json"):
        result = session.load_lens(path=path)
    assert _rest(result["warnings"]) == []


@pytest.mark.parametrize("fail", [None, RuntimeError("boom")])
def test_the_callers_warning_filters_are_unchanged(
    session, tmp_path, monkeypatch, fail
):
    _fake_zmx_loader(monkeypatch, [(UserWarning, "said")], fail=fail)
    path = _file(tmp_path, "a.zmx")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        before = list(warnings.filters)
        if fail is None:
            session.load_lens(path=path)
        else:
            with pytest.raises(RuntimeError) as raised:
                session.load_lens(path=path)
            assert str(raised.value) == "boom"
        assert warnings.filters == before


def test_the_recording_filter_ends_with_the_parent_call(
    session, tmp_path, monkeypatch
):
    """Seen inside the tool call, since ``numpy_backend`` restores them after it."""
    seen = []

    def look(lens):
        seen.append(list(warnings.filters))
        return []

    monkeypatch.setattr(session_module, "_loose_glass_warnings", look)
    _fake_zmx_loader(monkeypatch, [(UserWarning, "said")])
    session.load_lens(sample="CookeTriplet")
    session.load_lens(path=_file(tmp_path, "a.zmx"))
    assert seen[0] == seen[1]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"path": "nope.zmx", "sample": "CookeTriplet"},
            "Give exactly one of 'path' or 'sample'.",
        ),
        ({}, "Give exactly one of 'path' or 'sample'."),
        ({"path": "nope.zmx"}, "No such file: nope.zmx"),
    ],
)
def test_wrong_arguments_refuse_as_before(session, kwargs, message):
    with pytest.raises(ValueError) as raised:
        session.load_lens(**kwargs)
    assert str(raised.value) == message


def _check_resolved_suffix_decides(session, monkeypatch) -> None:
    """``current`` leads to a .zmx file and ``alias.zmx`` to a .json file."""

    def load(cls, filepath):
        warnings.warn("from json", UserWarning, stacklevel=1)
        return CookeTriplet()

    monkeypatch.setattr(optiland_handler, "load_obj_from_json", load)
    _fake_zmx_loader(monkeypatch, [(UserWarning, "from zmx")])
    assert _rest(session.load_lens(path="current")["warnings"]) == ["from zmx"]
    with pytest.warns(UserWarning, match="from json"):
        assert _rest(session.load_lens(path="alias.zmx")["warnings"]) == []


def test_the_resolved_file_decides_through_links(session, tmp_path, monkeypatch):
    _file(tmp_path, "real.zmx")
    _file(tmp_path, "real.json")
    try:
        (tmp_path / "current").symlink_to(tmp_path / "real.zmx")
        (tmp_path / "alias.zmx").symlink_to(tmp_path / "real.json")
    except OSError as exc:
        pytest.skip(f"the system refuses to make links: {exc}")
    _check_resolved_suffix_decides(session, monkeypatch)


def test_the_resolved_file_decides(session, tmp_path, monkeypatch):
    """The same without links: ``_resolve`` is faked to follow them."""
    targets = {
        "current": tmp_path / _file(tmp_path, "real.zmx"),
        "alias.zmx": tmp_path / _file(tmp_path, "real.json"),
    }
    monkeypatch.setattr(session, "_resolve", targets.__getitem__)
    _check_resolved_suffix_decides(session, monkeypatch)


def _aimed(session, mode: str) -> str:
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    lens = session._lenses[handle]
    lens.ray_tracer.set_aiming(mode)
    return handle


@pytest.mark.parametrize("mode", ["iterative", "robust"])
@pytest.mark.parametrize("suffix", [".zmx", ".ZMX"])
def test_saving_zmx_says_the_ray_aiming_is_lost(session, suffix, mode):
    result = session.save_lens(_aimed(session, mode), f"out{suffix}")
    assert result["warnings"][0] == _aim_text(mode)
    json.dumps(result, allow_nan=False)
    # When this fails, the file carries the ray aiming: drop the warning.
    back = session.load_lens(path=f"out{suffix}")
    assert back["warnings"][0] == _AIMING_ON  # it came with paraxial aiming


@pytest.mark.parametrize(
    ("mode", "suffix"),
    [
        ("robust", ".json"),
        ("robust", ".seq"),
        ("robust", ".len"),
        ("paraxial", ".zmx"),
    ],
)
def test_no_ray_aiming_warning_where_nothing_is_lost(session, mode, suffix):
    result = session.save_lens(_aimed(session, mode), f"out{suffix}")
    assert [t for t in result["warnings"] if t.startswith("ray_aiming:")] == []


@pytest.mark.parametrize("mode", ["robust", "paraxial"])
def test_the_ray_aiming_warning_is_not_counted_or_cut(session, monkeypatch, mode):
    def write(lens, path):
        with open(path, "w", encoding="utf-8") as file:
            file.write("x")
        return [f"writer {i}" for i in range(25)]

    monkeypatch.setattr(fileio, "save_zemax_file", write)
    result = session.save_lens(_aimed(session, mode), "out.zmx")
    expected = [f"writer {i}" for i in range(20)] + ["... 5 more"]
    if mode == "robust":
        expected = [_aim_text(mode), *expected]
    assert result["warnings"] == expected


def test_the_ray_aiming_is_read_before_the_file_is_written(session, monkeypatch):
    def write(lens, path):
        lens.ray_tracer.set_aiming("paraxial")
        with open(path, "w", encoding="utf-8") as file:
            file.write("x")

    monkeypatch.setattr(fileio, "save_zemax_file", write)
    result = session.save_lens(_aimed(session, "robust"), "out.zmx")
    assert result["warnings"] == [_aim_text("robust")]


@pytest.mark.parametrize("name", samples.__all__)
def test_every_sample_loads_without_a_warning(session, name):
    result = session.load_lens(sample=name)
    if session._get(result["handle"]).obj_space_telecentric:
        assert result["warnings"] == []
    else:
        assert result["warnings"] == [_AIMING_ON]


def test_the_descriptions_name_their_case():
    load = " ".join(inspect.getdoc(DesignSession.load_lens).split())
    save = " ".join(inspect.getdoc(DesignSession.save_lens).split())
    assert "For a .zmx file, ``warnings`` also holds what Optiland said" in load
    assert "model glass" in load
    assert "A .zmx file does not carry ray aiming" in save


def test_a_raising_loader_does_not_leak_the_recording_filter(
    session, tmp_path, monkeypatch
):
    """Seen as ``numpy_backend`` is left, before it restores both on its own."""
    real = session_module.numpy_backend
    left = []

    @contextlib.contextmanager
    def watched():
        with real():
            try:
                yield
            finally:
                left.append((list(warnings.filters), warnings.showwarning))

    _fake_zmx_loader(monkeypatch, [(UserWarning, "said")], fail=RuntimeError("boom"))
    path = _file(tmp_path, "a.zmx")
    monkeypatch.setattr(session_module, "numpy_backend", watched)
    with real():
        before = (list(warnings.filters), warnings.showwarning)
    left.clear()
    with pytest.raises(RuntimeError, match="boom"):
        session.load_lens(path=path)
    # the tool's block is nested: the inner exit shows a leak, the outer one not
    assert left == [before] * len(left) != []


def test_a_dropped_warning_is_not_raised_under_an_error_filter(
    session, tmp_path, monkeypatch
):
    said = [(DeprecationWarning, "old"), (UserWarning, "user")]
    _fake_zmx_loader(monkeypatch, said)
    path = _file(tmp_path, "a.zmx")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = session.load_lens(path=path)
    assert _rest(result["warnings"]) == ["user"]


def test_a_dropped_warning_is_not_raised_again_to_the_caller(
    session, tmp_path, monkeypatch
):
    said = [(DeprecationWarning, "old"), (RuntimeWarning, "odd")]
    _fake_zmx_loader(monkeypatch, said)
    path = _file(tmp_path, "a.zmx")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.load_lens(path=path)
    assert [str(w.message) for w in caught if str(w.message) in ("old", "odd")] == []


@pytest.mark.parametrize(
    ("converter", "name"),
    [(CodeVToOpticConverter, "a.seq"), (OsloToOpticConverter, "a.len")],
)
def test_seq_and_len_loads_record_nothing(
    session, tmp_path, monkeypatch, converter, name
):
    def read(self, source):
        warnings.warn("from the reader", UserWarning, stacklevel=1)
        return CookeTriplet()

    monkeypatch.setattr(converter, "read", read)
    path = _file(tmp_path, name)
    with pytest.warns(UserWarning, match="from the reader"):
        result = session.load_lens(path=path)
    assert _rest(result["warnings"]) == []


def test_a_writer_text_like_the_ray_aiming_one_is_kept_beside_it(
    session, monkeypatch
):
    def write(lens, path):
        with open(path, "w", encoding="utf-8") as file:
            file.write("x")
        return [_aim_text("robust")[:200]]

    monkeypatch.setattr(fileio, "save_zemax_file", write)
    result = session.save_lens(_aimed(session, "robust"), "out.zmx")
    text = _aim_text("robust")
    assert result["warnings"] == [text, text[:200]]


# A .zmx file with a glass that Optiland does not have. The glasses S-ONE and
# S-TWO and every number here are made up.

# The GLAS lines of the DoubleGauss file, in file order.
_PLACEHOLDER = "1.5 40"
_GLASSES = (
    ("S-ONE", _PLACEHOLDER),
    ("N-SK2", _PLACEHOLDER),
    ("S-TWO", _PLACEHOLDER),
    ("F5", _PLACEHOLDER),
    ("S-ONE", _PLACEHOLDER),
    ("N-SK16", _PLACEHOLDER),
)
# Conrady's formula, n = a + b / w + c / w**3.5, with c = 0: a and b.
_AGF_GLASSES = {"S-ONE": (1.61, 0.012), "S-TWO": (1.72, 0.021)}
_WAVELENGTH = 0.55


def _glass_file(
    session, tmp_path, glasses=_GLASSES, *, gcat="GCAT SCHOTT MISC"
) -> dict[str, list[int]]:
    """Write ``b.zmx`` with these GLAS lines; return the surfaces of each name."""
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    session.save_lens(handle, "a.zmx")
    lines = (tmp_path / "a.zmx").read_bytes().decode("utf-16").splitlines(True)
    rows = iter(glasses)
    surfaces: dict[str, list[int]] = {}
    written = []
    surface = None
    for line in lines:
        tokens = line.split()
        if tokens[:1] == ["SURF"]:
            surface = int(tokens[1])
        if tokens[:1] == ["GCAT"]:
            if gcat is None:
                continue
            line = f"{gcat}\r\n"
        if tokens[:1] == ["GLAS"]:
            name, values = next(rows)
            surfaces.setdefault(name, []).append(surface)
            line = f"  GLAS {name} 0 0 {values}\r\n"
        written.append(line)
    assert next(rows, None) is None
    (tmp_path / "b.zmx").write_bytes("".join(written).encode("utf-16"))
    return surfaces


def _agf_folder(tmp_path, monkeypatch, file: str, names) -> None:
    """A folder with one AGF file of these names, set in the variable."""
    folder = tmp_path / "glasscat"
    folder.mkdir()
    text = "".join(
        f"NM {name} 5 0 {a} 40\nCD {a} {b} 0.0\nLD 0.3 2.5\n"
        for name in names
        for a, b in [_AGF_GLASSES.get(name.upper(), (1.55, 0.01))]
    )
    (folder / file).write_text(text, encoding="ascii")
    monkeypatch.setenv("OPTILAND_AGF_PATH", str(folder))


def _refusal(session) -> str:
    with pytest.raises(ValueError) as raised:
        session.load_lens(path="b.zmx")
    if str(raised.value).startswith("[unknown_material]"):
        assert "is not in the GCAT catalogs" in str(raised.value.__cause__)
    return str(raised.value)


def _glass_refusal(names: str, catalogs: str | None, fix: str) -> str:
    said = (
        "The file names no catalog."
        if catalogs is None
        else f"The catalogs the file names: {catalogs}."
    )
    return (
        "[unknown_material] not in the glass catalogs of this file as Optiland has "
        f"them, and without nd and vd of its own: {names}. {said} Fix: {fix}"
    )


def test_unknown_glasses_are_refused_with_every_name(session, tmp_path):
    _glass_file(session, tmp_path)
    with contextlib.closing(DesignSession(tmp_path)) as fresh:
        text = _refusal(fresh)
        assert text == _glass_refusal(
            "S-ONE, S-TWO", "SCHOTT MISC", session_module._GLASS_FIX
        )
        assert "OPTILAND_AGF_PATH" in text
        assert '"GLAS <name> 0 0 <nd> <vd>"' in text
        assert "maker's data sheet" in text
        for known in ("N-SK2", "F5", "N-SK16"):
            assert known not in text
        # nothing was stored
        assert fresh.load_lens(sample="DoubleGauss")["handle"] == "lens-1"


def test_the_agf_files_of_the_variable_give_the_glasses(session, tmp_path, monkeypatch):
    surfaces = _glass_file(session, tmp_path)
    _agf_folder(tmp_path, monkeypatch, "MISC.agf", ["S-ONE", "S-TWO"])
    result = session.load_lens(path="b.zmx")
    assert _rest(result["warnings"]) == []
    lens = session._lenses[result["handle"]]
    for name, (a, b) in _AGF_GLASSES.items():
        for surface in surfaces[name]:
            index = lens.surfaces[surface].material_post.n(_WAVELENGTH)
            assert float(index) == pytest.approx(a + b / _WAVELENGTH, rel=1e-12)


@pytest.mark.parametrize(("has", "lacks"), [("s-one", "S-TWO"), ("s-two", "S-ONE")])
def test_only_the_glass_an_agf_file_lacks_is_named(
    session, tmp_path, monkeypatch, has, lacks
):
    _glass_file(session, tmp_path)
    _agf_folder(tmp_path, monkeypatch, "MISC.agf", [has])
    assert _refusal(session) == _glass_refusal(
        lacks, "SCHOTT MISC", session_module._GLASS_FIX
    )


def test_an_agf_file_stands_for_its_whole_catalog(session, tmp_path, monkeypatch):
    """N-SK16 is in Optiland's own schott, but not in this SCHOTT.agf."""
    _glass_file(session, tmp_path)
    _agf_folder(tmp_path, monkeypatch, "SCHOTT.agf", ["N-SK2", "F5"])
    assert _refusal(session) == _glass_refusal(
        "S-ONE, S-TWO, N-SK16", "SCHOTT MISC", session_module._GLASS_FIX
    )


def test_nd_and_vd_written_into_a_copy_load_it(session, tmp_path):
    values = {"S-ONE": "1.61 55.0", "S-TWO": "1.72 30.0"}
    surfaces = _glass_file(
        session,
        tmp_path,
        [(name, values.get(name, old)) for name, old in _GLASSES],
    )
    warns = _rest(session.load_lens(path="b.zmx")["warnings"])
    expected = sorted((surface, name) for name in values for surface in surfaces[name])
    assert warns == [
        f"Surface {surface}: glass {name} is not in the GCAT catalogs "
        f"['schott', 'misc']; modelled from nd = {values[name].split()[0]}, "
        f"vd = {values[name].split()[1]}."
        for surface, name in expected
    ]


def test_another_refusal_of_the_reader_stays_as_it_is(session, tmp_path):
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    session.save_lens(handle, "a.zmx")
    text = (tmp_path / "a.zmx").read_bytes().decode("utf-16")
    changed = text.replace("TYPE STANDARD", "TYPE XPOLYNOM")
    assert changed != text
    (tmp_path / "b.zmx").write_bytes(changed.encode("utf-16"))
    assert _refusal(session) == "Unsupported Zemax surface type: xpolynom"


def test_a_file_without_catalogs_is_not_sent_to_look_for_them(session, tmp_path):
    _glass_file(session, tmp_path, gcat=None)
    text = _refusal(session)
    assert text == _glass_refusal(
        "S-ONE, N-SK2, S-TWO, F5, N-SK16", None, session_module._GLASS_DATA_FIX
    )
    assert "OPTILAND_AGF_PATH" not in text


# (the lines of one surface, the name they make missing or None)
_HELPER_SURFACES = (
    (["GLAS"], None),
    (["GLAS S-\u00c9 0 0 1.5 40"], "S-\u00c9"),
    (["GLAS S-BARE"], "S-BARE"),
    (["GLAS MIRROR 0 0 1.5 40"], None),
    (["GLAS Mirror 0 0 1.5 40"], None),
    (["GLAS ___BLANK 0 0 1.5 40"], None),
    (["GLAS S-MODEL 1 0 1.5 40"], None),
    (["GLAS 517642 0 0 1.5 40"], None),
    (["GLAS 517.642 0 0 1.5 40"], None),
    (["GLAS S-OWN 0 0 1.62 36"], None),
    (["GLAS S-COMMA 0 0 1,62 36,5"], None),
    (["GLAS S-VD 0 0 1.5 50"], None),
    (["GLAS S-ND 0 0 1.6 40"], None),
    (["GLAS S-517642A 0 0 1.5 40"], "S-517642A"),
    (["HIDE 0 0", "GLAS S-SHORT 0 0 1.5 40"], "S-SHORT"),
    (["GLAS S-HALF 0 0 1,5 40"], "S-HALF"),
    (["GLAS S-FLAT 0 0 1.0 40"], "S-FLAT"),
    (["HIDE 0 0 0 0 0 1", "GLAS S-HIDDEN 0 0 1.5 40"], None),
    (["HIDE 0 0 0 0 0 0", "GLAS S-SHOWN 0 0 1.5 40"], "S-SHOWN"),
    (["GLAS N-SK16 0 0 1.5 40"], None),
    (["GLAS S-BARE"], None),
    (["GLAS S-KEPT 0 0 1.62 36", "GLAS S-SECOND 0 0 1.5 40"], None),
    (["GLAS S-FIRST 0 0 1.5 40"], None),
)


@pytest.mark.parametrize("encoding", ["utf-16", "utf-8", "latin-1"])
def test_the_glasses_listed_from_the_text(tmp_path, encoding):
    lines = ["VERS 240000", "", "GCAT NOSUCH", "GCAT SCHOTT Misc"]
    for number, (body, _) in enumerate(_HELPER_SURFACES):
        lines += [f"SURF {number}", *(f"  {line}" for line in body)]
    lines.append("SURF")
    file = tmp_path / "a.zmx"
    file.write_bytes("\r\n".join(lines).encode(encoding))
    missing = [name for _, name in _HELPER_SURFACES if name is not None]
    assert session_module._zmx_glasses(file, "S-FIRST") == (
        ["S-FIRST", *missing],
        ["SCHOTT", "Misc"],
    )


def test_a_file_that_is_gone_gives_the_first_glass_alone(tmp_path):
    found = session_module._zmx_glasses(tmp_path / "gone.zmx", "S-ONE")
    assert found == (["S-ONE"], [])


def test_a_file_that_cannot_be_decoded_gives_the_first_glass_alone(tmp_path):
    (tmp_path / "a.zmx").write_bytes(b"\xff\xfe\x00")
    found = session_module._zmx_glasses(tmp_path / "a.zmx", "S-ONE")
    assert found == (["S-ONE"], [])


def test_an_agf_file_that_cannot_be_read_leaves_the_catalog_names(
    tmp_path, monkeypatch
):
    _agf_folder(tmp_path, monkeypatch, "SCHOTT.agf", ["F5"])
    read = []

    def locked(path):
        read.append(path)
        raise PermissionError(path)

    monkeypatch.setattr(session_module, "read_agf", locked)
    file = tmp_path / "a.zmx"
    file.write_text("GCAT SCHOTT\nSURF 1\n  GLAS S-TWO 0 0 1.5 40\n")
    found = session_module._zmx_glasses(file, "S-ONE")
    assert found == (["S-ONE"], ["SCHOTT"])
    assert len(read) == 1
