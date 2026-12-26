"""The candidate store.

The mutations these catch: a seq counted from the files on disk instead of from the
manifest's rows, a sha256 taken from the lens dict instead of the written bytes, a stray
name overwritten instead of stepped over, one global counter instead of one per design,
a gate that is skipped, that ignores the recorded grade, or that reads ``!= "fail"``
instead of ``== "pass"``, a forced promotion whose reason is dropped, a promote that
trusts the manifest's hash without re-hashing the file, and a ``force`` that overrules a
re-hash, a keeper written from the live session lens instead of the candidate's bytes, a
broken manifest quietly reset to empty, a half-written store left behind when a write
fails, any lost argument check, code or fix, and a result a strict ``json.dumps``
rejects, a save that stores its copy under the handle, and a row that can name any file
it likes, a store reached through a link, an uppercase or reserved name and a byte that
is not UTF-8. Also these mutations: the manifest encoder and the candidate writer
raising anything at all, a dangling link at a candidate name, the resolved criteria path
in a row, further manifest tamperings, a refused grade and the full not-promotable
message, argument refusals that outrank a broken manifest, a directory at the keeper
name, and the instructions' Candidates paragraph in its place.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os

import pytest

pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.design import numpy_backend  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

NAME = "cooke"
CRITERIA = "task.criteria.json"
KEEPER = "BEST_cooke.json"
CANDIDATE = "candidates/cooke_001.json"
MANIFEST = "candidates/cooke.manifest.json"
# The two remedies the store is required to give,
# restated here so that changing either one in the code fails a test.
STORE_FIX = "remove or rename what blocks 'candidates' under the server's root"
READ_FIX = "move the broken file aside; the other candidate files stay usable"
# The remedy the not-promotable gate is required to give,
# pinned whole so that shortening or rewording it in the code fails a test.
NOT_PROMOTABLE_FIX = (
    "fix the lens and save a new candidate, or pass force=true with a reason"
)
ROW_KEYS = {
    "seq",
    "label",
    "parent_seq",
    "sha256",
    "verify",
    "grade",
    "promoted",
}
SAVE_KEYS = {
    "name",
    "seq",
    "path",
    "sha256",
    "label",
    "parent_seq",
    "verify",
    "grade",
    "index_advanced",
    "manifest",
}
PROMOTE_KEYS = {
    "name",
    "seq",
    "best_path",
    "sha256",
    "forced",
    "reason",
    "verify",
    "grade",
    "replaced",
}


# --- helpers ----------------------------------------------------------------


def _dumps(result):
    return json.dumps(result, allow_nan=False)


def _shape(lens):
    """A comparable snapshot of a lens: its own ``to_dict``, JSON-rendered."""
    return json.dumps(lens.to_dict(), sort_keys=True, default=str)


def _tree(root):
    """Every path under ``root``, with the bytes of each file."""
    snapshot = {}
    for path in sorted(root.rglob("*")):
        key = path.relative_to(root).as_posix()
        snapshot[key] = None if path.is_dir() else path.read_bytes()
    return snapshot


def _store(tmp_path):
    return tmp_path / "candidates"


def _manifest_path(tmp_path, name=NAME):
    return _store(tmp_path) / f"{name}.manifest.json"


def _read_manifest(tmp_path, name=NAME):
    return json.loads(_manifest_path(tmp_path, name).read_text(encoding="utf-8"))


def _put_manifest(tmp_path, rows, name=NAME):
    """Write a design's manifest by hand, as a tampering test must."""
    _store(tmp_path).mkdir(exist_ok=True)
    document = {"name": name, "rows": rows}
    _manifest_path(tmp_path, name).write_bytes(
        json.dumps(document, ensure_ascii=False, indent=2).encode("utf-8")
    )


def _row(seq, **changes):
    """A well-formed manifest row, with ``changes`` laid over it."""
    row = {
        "seq": seq,
        "label": None,
        "parent_seq": None,
        "sha256": "0" * 64,
        "verify": {"verdict": "pass", "why": "every check passed"},
        "grade": None,
        "promoted": None,
    }
    return _tamper(row, changes)


def _tamper(row, changes):
    """A copy of ``row`` with ``changes`` laid over it (``...`` deletes)."""
    out = dict(row)
    for key, value in changes.items():
        if value is ...:
            out.pop(key, None)
        else:
            out[key] = value
    return out


def _thin(session, handle, thickness=0.3, index=1):
    """Thin an element until its edge goes negative, as the helper tests do."""
    lens = session._get(handle)
    with numpy_backend():
        lens.updater.set_thickness(thickness, index)
    return lens


def _symlink(link, target, **kwargs):
    try:
        os.symlink(target, link, **kwargs)
    except (OSError, NotImplementedError):
        pytest.skip("this OS cannot create symbolic links here")


def _patch_replace(monkeypatch, failures):
    """Make ``os.replace`` raise on the calls ``failures`` names.

    ``failures`` maps a destination file name to the numbers of the calls to
    it that fail, counting from zero, so a test can break the keeper write
    while letting the manifest write beside it stand.
    """
    real = os.replace
    counts = {}

    def replace(src, dst):
        key = os.path.basename(str(dst))
        hit = counts.get(key, 0)
        counts[key] = hit + 1
        if hit in failures.get(key, ()):
            raise OSError(28, "No space left on device")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", replace)


def _criteria_row(cid, metric, *, comparator="le", threshold=1.0, klass="required"):
    return {
        "id": cid,
        "metric": metric,
        "class": klass,
        "comparator": comparator,
        "threshold": threshold,
        "sources": [{"section": "acceptance", "quote": f"{cid}, in the brief"}],
    }


def _write_criteria(tmp_path, rows, name=CRITERIA):
    """A synthetic criteria file for CookeTriplet (f/5, 20 deg, 3 wavelengths)."""
    document = {
        "task_id": "synthetic-store",
        "system": {
            "aperture_type": "FNO",
            "aperture_value": 5.0,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": 20.0,
            "field_rel_tol": 0.005,
            "wavelengths_um": [0.48, 0.55, 0.65],
            "primary_wavelength_um": 0.55,
            "wavelength_weights": [1.0, 1.0, 1.0],
            "require_real_glass": True,
        },
        "criteria": rows,
    }
    (tmp_path / name).write_text(json.dumps(document), encoding="utf-8")
    return name


def _assert_lens_unchanged(session, handle, lens, shape):
    """The lens under the handle is the same object and says the same thing."""
    assert session._get(handle) is lens
    assert _shape(session._get(handle)) == shape


def _tampered_candidate(tmp_path, index=40, name="cooke_001.json"):
    """Change one byte of a saved candidate and answer the new bytes."""
    path = _store(tmp_path) / name
    body = bytearray(path.read_bytes())
    body[index] = 0xFF if body[index] != 0xFF else 0x20
    path.write_bytes(bytes(body))
    return bytes(body)


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


# --- two saves, their files, their rows and their hashes --------------------


def test_two_saves_number_the_files_and_record_their_hashes(session, cooke, tmp_path):
    first = session.save_candidate(cooke, NAME)
    second = session.save_candidate(cooke, NAME, label="wide")
    assert (first["seq"], second["seq"]) == (1, 2)
    assert first["path"] == CANDIDATE
    assert second["path"] == "candidates/cooke_002_wide.json"
    assert first["manifest"] == MANIFEST
    assert first["index_advanced"] is False and second["index_advanced"] is False
    assert set(first) == SAVE_KEYS and set(second) == SAVE_KEYS
    assert set(first["verify"]) == {"verdict", "why"}
    assert first["verify"]["verdict"] == "pass"
    assert first["grade"] is None and second["grade"] is None
    _dumps(first)
    _dumps(second)
    document = _read_manifest(tmp_path)
    assert set(document) == {"name", "rows"}
    assert document["name"] == NAME
    assert [row["seq"] for row in document["rows"]] == [1, 2]
    for row, result in zip(document["rows"], (first, second), strict=True):
        assert set(row) == ROW_KEYS
        assert row["seq"] == result["seq"]
        assert row["label"] == result["label"]
        assert row["parent_seq"] is None
        assert row["grade"] is None and row["promoted"] is None
        assert row["verify"] == result["verify"]
        body = (tmp_path / result["path"]).read_bytes()
        assert row["sha256"] == result["sha256"] == hashlib.sha256(body).hexdigest()
        assert len(row["sha256"]) == 64
    # mutation: the hash of the lens dict, which is not the hash of its bytes
    as_dict = _shape(session._get(cooke)).encode("utf-8")
    assert first["sha256"] != hashlib.sha256(as_dict).hexdigest()
    again = session.load_lens(path=first["path"])["handle"]
    assert _shape(session._get(again)) == _shape(session._get(cooke))


def test_a_deleted_candidate_does_not_hand_back_its_seq(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    session.save_candidate(cooke, NAME)
    (_store(tmp_path) / "cooke_001.json").unlink()
    third = session.save_candidate(cooke, NAME)
    # mutation: one file left on disk would read as "the next seq is 2"
    assert third["seq"] == 3
    assert third["index_advanced"] is False
    assert [row["seq"] for row in _read_manifest(tmp_path)["rows"]] == [1, 2, 3]


# --- a stray file is stepped over, never overwritten ------------------------


def test_a_stray_file_beyond_the_rows_is_stepped_over(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    session.save_candidate(cooke, NAME)
    stray = _store(tmp_path) / "cooke_003.json"
    stray.write_bytes(b"not a lens, and no manifest mentions it")
    fourth = session.save_candidate(cooke, NAME)
    assert fourth["seq"] == 4 and fourth["index_advanced"] is True
    assert fourth["path"] == "candidates/cooke_004.json"
    assert stray.read_bytes() == b"not a lens, and no manifest mentions it"
    assert [row["seq"] for row in _read_manifest(tmp_path)["rows"]] == [1, 2, 4]


def test_a_stray_folder_at_the_next_name_is_stepped_over_too(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    (_store(tmp_path) / "cooke_002.json").mkdir()
    nxt = session.save_candidate(cooke, NAME)
    assert nxt["seq"] == 3 and nxt["index_advanced"] is True
    assert (_store(tmp_path) / "cooke_002.json").is_dir()


def test_a_dangling_link_at_the_next_name_is_stepped_over(session, cooke, tmp_path):
    """A link whose target is gone still stands at the name."""
    _store(tmp_path).mkdir(exist_ok=True)
    link = _store(tmp_path) / "cooke_001.json"
    _symlink(link, tmp_path / "gone.json")
    saved = session.save_candidate(cooke, NAME)
    # mutation: Path.exists in place of os.path.lexists, which reads a
    # dangling link as free space and so would write the candidate at seq 1
    assert saved["seq"] == 2 and saved["index_advanced"] is True
    assert saved["path"] == "candidates/cooke_002.json"
    assert link.is_symlink() and not link.exists()
    assert not (tmp_path / "gone.json").exists()
    assert (_store(tmp_path) / "cooke_002.json").is_file()
    assert [row["seq"] for row in _read_manifest(tmp_path)["rows"]] == [2]


# --- one counter per design -------------------------------------------------


def test_each_name_keeps_its_own_counter(session, cooke, tmp_path):
    a = session.save_candidate(cooke, "a")
    b = session.save_candidate(cooke, "b")
    # mutation: one counter shared by every design
    assert (a["seq"], b["seq"]) == (1, 1)
    assert (a["path"], b["path"]) == (
        "candidates/a_001.json",
        "candidates/b_001.json",
    )
    assert (a["manifest"], b["manifest"]) == (
        "candidates/a.manifest.json",
        "candidates/b.manifest.json",
    )
    assert _read_manifest(tmp_path, "a")["rows"][0]["sha256"] == a["sha256"]
    assert _read_manifest(tmp_path, "b")["rows"][0]["sha256"] == b["sha256"]


# --- the verdicts are recorded, and they gate the keeper --------------------


def test_a_failing_verdict_is_recorded_and_bars_the_keeper(session, cooke, tmp_path):
    _thin(session, cooke)
    saved = session.save_candidate(cooke, NAME)
    assert saved["verify"]["verdict"] == "fail"
    assert "edge thickness" in saved["verify"]["why"]
    row = _read_manifest(tmp_path)["rows"][0]
    assert row["verify"] == {"verdict": "fail", "why": saved["verify"]["why"]}
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    # mutation: the gate is skipped
    assert text.startswith("[optic_refused] "), text
    assert "candidate cooke seq 1 is not promotable: verify fail" in text
    # mutation: the fix shortened or reworded away from the pinned text
    assert f"Fix: {NOT_PROMOTABLE_FIX}" in text
    assert not (tmp_path / KEEPER).exists()
    assert _read_manifest(tmp_path)["rows"][0]["promoted"] is None


def test_a_failing_grade_is_recorded_and_named_by_the_gate(session, cooke, tmp_path):
    _write_criteria(tmp_path, [_criteria_row("fast", "fno", threshold=1e-9)])
    saved = session.save_candidate(cooke, NAME, criteria_path=CRITERIA)
    assert set(saved) == SAVE_KEYS
    assert saved["verify"]["verdict"] == "pass"
    assert set(saved["grade"]) == {"verdict", "why", "warnings"}
    assert saved["grade"]["verdict"] == "fail"
    _dumps(saved)
    row = _read_manifest(tmp_path)["rows"][0]
    assert set(row["grade"]) == {
        "verdict",
        "why",
        "criteria_path",
        "criteria_sha256",
    }
    assert row["grade"]["verdict"] == "fail"
    assert row["grade"]["criteria_path"] == CRITERIA
    raw = (tmp_path / CRITERIA).read_bytes()
    assert row["grade"]["criteria_sha256"] == hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    # mutation: the gate looks at verify alone
    assert "not promotable: verify pass, grade fail" in text
    assert not (tmp_path / KEEPER).exists()


def test_the_criteria_path_recorded_is_the_resolved_form(session, cooke, tmp_path):
    """Dots and absolute paths in the given path do not reach the row."""
    (tmp_path / "sub").mkdir()
    _write_criteria(
        tmp_path,
        [_criteria_row("fast", "fno", threshold=1e-9)],
        name="sub/task.criteria.json",
    )
    saved = session.save_candidate(
        cooke, NAME, criteria_path="sub/../sub/task.criteria.json"
    )
    assert saved["grade"]["verdict"] == "fail"
    row = _read_manifest(tmp_path)["rows"][0]
    # mutation: the raw input echoed into the row instead of the resolved
    # root-relative POSIX path of the file grade really read
    assert row["grade"]["criteria_path"] == "sub/task.criteria.json"
    assert ".." not in row["grade"]["criteria_path"]
    absolute = session.save_candidate(
        cooke, NAME, criteria_path=str(tmp_path / "sub" / "task.criteria.json")
    )
    assert absolute["grade"]["verdict"] == "fail"
    rows = _read_manifest(tmp_path)["rows"]
    # mutation: the absolute input echoed into the row instead of reduced
    # to the same root-relative POSIX path
    assert rows[1]["grade"]["criteria_path"] == "sub/task.criteria.json"


def test_a_passing_grade_is_recorded_and_still_promotes(session, cooke, tmp_path):
    passing = _criteria_row("efl", "efl_mm", comparator="within", threshold=[49.0, 51.0])
    _write_criteria(tmp_path, [passing])
    saved = session.save_candidate(cooke, NAME, criteria_path=CRITERIA)
    assert saved["grade"]["verdict"] == "pass"
    promoted = session.promote_best(NAME, 1)
    assert promoted["grade"] == {"verdict": "pass", "why": saved["grade"]["why"]}
    assert promoted["forced"] is False


def test_a_refused_verdict_is_not_a_pass_for_the_gate(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    row = _read_manifest(tmp_path)["rows"][0]
    forged = _tamper(row, {"verify": {"verdict": "refused", "why": "forged"}})
    _put_manifest(tmp_path, [forged])
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    # mutation: the gate tests != "fail", which lets "refused" through
    assert "not promotable: verify refused" in str(info.value)
    assert not (tmp_path / KEEPER).exists()


def test_a_refused_grade_bars_the_keeper(session, cooke, tmp_path):
    """A recorded grade of "refused" is not a pass either."""
    session.save_candidate(cooke, NAME)
    row = _read_manifest(tmp_path)["rows"][0]
    grade = {
        "verdict": "refused",
        "why": "the system could not be traced",
        "criteria_path": CRITERIA,
        "criteria_sha256": "a" * 64,
    }
    _put_manifest(tmp_path, [_tamper(row, {"grade": grade})])
    before = _tree(tmp_path)
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    # mutation: the grade test reads grade["verdict"] != "fail", which lets a
    # refused grade through the gate
    assert text.startswith("[optic_refused] "), text
    assert "not promotable: verify pass, grade refused" in text
    assert f"Fix: {NOT_PROMOTABLE_FIX}" in text
    assert not (tmp_path / KEEPER).exists()
    assert _tree(tmp_path) == before


def test_the_gate_names_both_verdicts_of_a_mixed_row(session, cooke, tmp_path):
    """A verify-fail row with a forged passing grade names both."""
    _thin(session, cooke)
    saved = session.save_candidate(cooke, NAME)
    assert saved["verify"]["verdict"] == "fail"
    row = _read_manifest(tmp_path)["rows"][0]
    grade = {
        "verdict": "pass",
        "why": "all rows passed",
        "criteria_path": CRITERIA,
        "criteria_sha256": "a" * 64,
    }
    _put_manifest(tmp_path, [_tamper(row, {"grade": grade})])
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    # mutation: the ", grade <g>" clause appended only when the grade itself
    # failed, which would hide the grade of a row verify already barred
    assert "not promotable: verify fail, grade pass" in text
    assert f"Fix: {NOT_PROMOTABLE_FIX}" in text
    assert not (tmp_path / KEEPER).exists()


def test_a_wellformed_recorded_grade_is_accepted(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    row = _read_manifest(tmp_path)["rows"][0]
    grade = {
        "verdict": "pass",
        "why": "all rows passed",
        "criteria_path": CRITERIA,
        "criteria_sha256": "a" * 64,
    }
    _put_manifest(tmp_path, [_tamper(row, {"grade": grade})])
    promoted = session.promote_best(NAME, 1)
    # the result says two keys, not the four the row holds
    assert promoted["grade"] == {"verdict": "pass", "why": "all rows passed"}


def test_a_recorded_grade_of_the_wrong_shape_is_refused(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    row = _read_manifest(tmp_path)["rows"][0]
    grade = {
        "verdict": "pass",
        "why": "all rows passed",
        "criteria_path": CRITERIA,
    }
    _put_manifest(tmp_path, [_tamper(row, {"grade": grade})])
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    assert "the four grade keys" in str(info.value)


# --- force needs a reason, and the reason is kept ---------------------------


@pytest.mark.parametrize("reason", [None, "", "   ", "\n\t "])
def test_force_without_a_reason_is_refused(session, cooke, tmp_path, reason):
    session.save_candidate(cooke, NAME)
    before = _tree(tmp_path)
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1, force=True, reason=reason)
    text = str(info.value)
    assert text.startswith("[bad_input] "), text
    assert "force needs a reason: say why this candidate is acceptable" in text
    assert _tree(tmp_path) == before


def test_force_is_refused_before_the_manifest_is_even_read(session, tmp_path):
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1, force=True)
    assert str(info.value).startswith("[bad_input] "), str(info.value)
    assert not _store(tmp_path).exists()
    assert not (tmp_path / KEEPER).exists()


def test_forcing_a_failing_candidate_keeps_it_and_stores_the_reason(
    session, cooke, tmp_path
):
    _thin(session, cooke)
    saved = session.save_candidate(cooke, NAME)
    promoted = session.promote_best(NAME, 1, force=True, reason="  the owner signed it  ")
    assert set(promoted) == PROMOTE_KEYS
    assert promoted["forced"] is True
    assert promoted["reason"] == "the owner signed it"
    assert promoted["sha256"] == saved["sha256"]
    assert promoted["verify"] == saved["verify"] and promoted["grade"] is None
    assert promoted["replaced"] is False
    _dumps(promoted)
    body = (_store(tmp_path) / "cooke_001.json").read_bytes()
    assert (tmp_path / KEEPER).read_bytes() == body
    row = _read_manifest(tmp_path)["rows"][0]
    # mutation: the reason is never stored
    assert row["promoted"] == {"forced": True, "reason": "the owner signed it"}


def test_forcing_a_passing_candidate_records_no_override(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    promoted = session.promote_best(NAME, 1, force=True, reason="belt and braces")
    assert promoted["forced"] is False
    assert promoted["reason"] == "belt and braces"
    row = _read_manifest(tmp_path)["rows"][0]
    assert row["promoted"] == {"forced": False, "reason": "belt and braces"}


def test_a_reason_without_force_is_a_note_and_a_blank_is_none(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    session.save_candidate(cooke, NAME)
    noted = session.promote_best(NAME, 1, reason="  noted  ")
    assert noted["forced"] is False and noted["reason"] == "noted"
    blank = session.promote_best(NAME, 2, reason="   ")
    assert blank["forced"] is False and blank["reason"] is None
    rows = _read_manifest(tmp_path)["rows"]
    assert rows[0]["promoted"] == {"forced": False, "reason": "noted"}
    assert rows[1]["promoted"] == {"forced": False, "reason": None}


# --- the bytes are re-hashed, and force cannot overrule it ------------------


def test_a_candidate_changed_on_disk_cannot_be_promoted(session, cooke, tmp_path):
    saved = session.save_candidate(cooke, NAME)
    session.promote_best(NAME, 1)
    keeper = tmp_path / KEEPER
    kept = keeper.read_bytes()
    body = _tampered_candidate(tmp_path)
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    # mutation: no re-hash, so the edited file would be kept as it stands
    assert text.startswith("[optic_refused] "), text
    assert "candidate cooke seq 1 changed on disk since it was saved" in text
    assert f"(sha256 {saved['sha256']} -> {hashlib.sha256(body).hexdigest()})" in text
    assert "Fix: save the lens again with save_candidate" in text
    assert keeper.read_bytes() == kept


def test_force_does_not_overrule_a_changed_candidate(session, cooke, tmp_path):
    saved = session.save_candidate(cooke, NAME)
    body = _tampered_candidate(tmp_path)
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1, force=True, reason="who is counting")
    text = str(info.value)
    assert text.startswith("[optic_refused] "), text
    # mutation: force skipping the re-hash
    assert "changed on disk since it was saved" in text
    assert saved["sha256"] in text and hashlib.sha256(body).hexdigest() in text
    assert "not promotable" not in text
    assert not (tmp_path / KEEPER).exists()


def test_a_byte_that_is_not_utf8_is_a_hash_mismatch(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    _tampered_candidate(tmp_path, index=7)
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    # the candidate's bytes are hashed raw, so a bad byte is not a decode error
    assert "changed on disk" in text
    assert "cannot be read" not in text


def test_a_missing_candidate_file_is_a_not_found(session, cooke, tmp_path):
    saved = session.save_candidate(cooke, NAME)
    (_store(tmp_path) / "cooke_001.json").unlink()
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    assert text.startswith("[not_found] "), text
    assert f"'{saved['path']}'" in text
    assert "cooke_001.json" in text


# --- the keeper is the candidate's bytes -----------------------------------


def test_the_keeper_follows_the_promotion_and_reports_the_replacement(
    session, cooke, tmp_path
):
    one = session.save_candidate(cooke, NAME)
    two = session.save_candidate(cooke, NAME, label="wide")
    keeper = tmp_path / KEEPER
    first = session.promote_best(NAME, 1)
    assert first["best_path"] == KEEPER
    assert first["replaced"] is False
    assert first["forced"] is False and first["reason"] is None
    assert first["sha256"] == one["sha256"]
    assert keeper.read_bytes() == (tmp_path / one["path"]).read_bytes()
    second = session.promote_best(NAME, 2)
    assert second["replaced"] is True
    assert second["sha256"] == two["sha256"]
    assert keeper.read_bytes() == (tmp_path / two["path"]).read_bytes()
    rows = _read_manifest(tmp_path)["rows"]
    assert [row["promoted"] is not None for row in rows] == [True, True]


def test_the_keeper_is_the_saved_bytes_not_the_live_lens(session, cooke, tmp_path):
    saved = session.save_candidate(cooke, NAME)
    session.set_surface(cooke, 1, radius=99.0)
    promoted = session.promote_best(NAME, 1)
    body = (_store(tmp_path) / "cooke_001.json").read_bytes()
    # mutation: BEST written from the lens in the session, which has moved on
    assert (tmp_path / KEEPER).read_bytes() == body
    assert promoted["sha256"] == saved["sha256"]
    later = session.save_candidate(cooke, NAME)
    assert later["sha256"] != saved["sha256"]
    assert (tmp_path / KEEPER).read_bytes() == body


# --- a broken manifest is refused, nothing is written -----------------------


def test_a_manifest_that_is_not_json_refuses_both_tools(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    _manifest_path(tmp_path).write_bytes(b'{"name": "cooke", "rows": [')
    before = _tree(tmp_path)
    for call in (
        lambda: session.save_candidate(cooke, NAME),
        lambda: session.promote_best(NAME, 1),
    ):
        with pytest.raises(ValueError) as info:
            call()
        text = str(info.value)
        # mutation: the broken manifest reset to empty, which reuses seq 1
        assert text.startswith("[optic_refused] "), text
        assert f"the manifest '{MANIFEST}' cannot be read:" in text
        assert f"Fix: {READ_FIX}" in text
    assert _tree(tmp_path) == before


@pytest.mark.parametrize(
    ("seq", "force", "reason", "code"),
    [
        (0, False, None, "out_of_range"),
        (True, False, None, "bad_input"),
        (1, "yes", None, "bad_input"),
        (1, True, None, "bad_input"),
        (1, True, "  ", "bad_input"),
    ],
)
def test_argument_refusals_outrank_a_broken_manifest(
    session, tmp_path, seq, force, reason, code
):
    """The argument checks answer before the broken manifest is touched."""
    _store(tmp_path).mkdir()
    _manifest_path(tmp_path).write_bytes(b'{"name": "cooke", "rows": [')
    manifest_before = _manifest_path(tmp_path).read_bytes()
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, seq, force=force, reason=reason)
    text = str(info.value)
    # mutation: the manifest read moved before the argument checks, which
    # turns every one of these into the [optic_refused] of the broken file
    assert text.startswith(f"[{code}] "), text
    assert "optic_refused" not in text
    assert _manifest_path(tmp_path).read_bytes() == manifest_before
    assert not (tmp_path / KEEPER).exists()


def test_a_manifest_that_is_not_utf8_is_refused(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    _manifest_path(tmp_path).write_bytes(b'{"name": "cooke", "rows": []}\xff{')
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME)
    text = str(info.value)
    assert text.startswith("[optic_refused] "), text
    assert f"the candidate store file '{MANIFEST}' cannot be read:" in text
    assert f"Fix: {READ_FIX}" in text


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_a_manifest_holding_a_json_constant_is_refused(
    session, cooke, tmp_path, constant
):
    session.save_candidate(cooke, NAME)
    hexdigits = "0" * 64
    document = (
        '{"name": "cooke", "rows": [{"seq": 1, "label": null, "parent_seq": null, '
        f'"sha256": "{hexdigits}", "verify": {{"verdict": "pass", "why": {constant}}}, '
        '"grade": null, "promoted": null}]}'
    )
    _manifest_path(tmp_path).write_text(document, encoding="utf-8")
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME)
    text = str(info.value)
    assert text.startswith("[optic_refused] "), text
    # mutation: the parse_constant dropped, which reads the constant as a
    # float and bars the row as "not two strings" without naming the number
    assert "is not a number a manifest may hold" in text


def test_a_manifest_nested_past_the_parse_limit_is_refused(session, cooke, tmp_path):
    """A manifest too deeply nested to parse is a refusal, not a bare crash."""
    session.save_candidate(cooke, NAME)
    deep = "[" * 20000 + "]" * 20000
    document = (
        '{"name": "cooke", "rows": [{"seq": 1, "label": null, "parent_seq": null, '
        f'"sha256": "{"0" * 64}", "verify": {{"verdict": "pass", "why": {deep}}}, '
        '"grade": null, "promoted": null}]}'
    )
    _manifest_path(tmp_path).write_text(document, encoding="utf-8")
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME)
    text = str(info.value)
    # RecursionError is not a ValueError: uncaught it leaves no code to branch on
    assert text.startswith("[optic_refused] "), text
    assert f"the manifest '{MANIFEST}' cannot be read:" in text
    assert f"Fix: {READ_FIX}" in text
    assert not (tmp_path / "candidates" / "cooke_002.json").exists()


def test_a_manifest_string_that_cannot_be_encoded_is_refused(session, cooke, tmp_path):
    """A forged lone surrogate is a failed manifest write, not a bare codec error."""
    session.save_candidate(cooke, NAME)
    row = _read_manifest(tmp_path)["rows"][0]
    forged = _tamper(row, {"verify": {"verdict": "pass", "why": "\ud800"}})
    # written with escapes, so the file is UTF-8 and the string parses back
    _manifest_path(tmp_path).write_text(
        json.dumps({"name": NAME, "rows": [forged]}), encoding="utf-8"
    )
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    assert text.startswith("[write_failed] "), text
    assert f"remove or rename what blocks '{MANIFEST}' under the server's root" in text
    assert not (tmp_path / KEEPER).exists()


def test_a_manifest_that_names_another_design_is_refused(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    _manifest_path(tmp_path).write_text(
        json.dumps({"name": "other", "rows": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    assert "cannot be read" in str(info.value)


def test_a_manifest_whose_rows_is_not_a_list_is_refused(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    _manifest_path(tmp_path).write_text(
        json.dumps({"name": NAME, "rows": {}}), encoding="utf-8"
    )
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    assert "'rows' is not a list" in str(info.value)


def test_rows_must_follow_each_other_in_order(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    session.save_candidate(cooke, NAME)
    rows = _read_manifest(tmp_path)["rows"]
    _put_manifest(tmp_path, [rows[1], rows[0]])
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME)
    assert "does not follow the seq before it" in str(info.value)


@pytest.mark.parametrize(
    "changes",
    [
        {"label": "../x"},
        {"label": "a_b"},
        {"seq": "1"},
        {"seq": True},
        {"seq": 0},
        {"sha256": "0" * 63},
        {"sha256": "0" * 65},
        {"parent_seq": True},
        {"parent_seq": 7},
        {"verify": {"verdict": "pass"}},
        {"verify": {"verdict": "pass", "why": 3}},
        {"verify": ...},
        {"grade": {"verdict": "pass", "why": "w", "criteria_path": "c.json"}},
        {
            "grade": {
                "verdict": "pass",
                "why": "w",
                "criteria_path": "c.json",
                "criteria_sha256": "not hex",
            }
        },
        {"promoted": {"forced": "yes", "reason": None}},
        {"promoted": {"forced": True, "reason": 5}},
        {"promoted": {"forced": True}},
        {"seq": 1, "extra": 1},
    ],
)
def test_a_row_that_breaks_the_schema_is_refused(session, cooke, tmp_path, changes):
    session.save_candidate(cooke, NAME)
    row = _read_manifest(tmp_path)["rows"][0]
    _put_manifest(tmp_path, [_tamper(row, changes)])
    before = _tree(tmp_path)
    for call in (
        lambda: session.save_candidate(cooke, NAME),
        lambda: session.promote_best(NAME, 1),
    ):
        with pytest.raises(ValueError) as info:
            call()
        text = str(info.value)
        assert text.startswith("[optic_refused] "), text
        assert f"the manifest '{MANIFEST}' cannot be read:" in text
        assert f"Fix: {READ_FIX}" in text
    assert _tree(tmp_path) == before


def _good_grade(**changes):
    """A well-formed grade record with ``changes`` laid over it."""
    grade = {
        "verdict": "pass",
        "why": "all rows passed",
        "criteria_path": CRITERIA,
        "criteria_sha256": "a" * 64,
    }
    grade.update(changes)
    return grade


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        ({"name": NAME, "rows": [_row(1, sha256="A" * 64)]}, "64 lowercase hex"),
        ({"name": NAME, "rows": [_row(1, sha256="z" * 64)]}, "64 lowercase hex"),
        (
            {"name": NAME, "rows": [_row(1, grade=_good_grade(criteria_sha256="A" * 64))]},
            "criteria_sha256 that is not hex",
        ),
        ({"name": NAME, "rows": [_row(1), _row(1)]}, "does not follow the seq"),
        ({"name": NAME, "rows": [_row(1, parent_seq=1)]}, "not an earlier seq"),
        (
            {"name": NAME, "rows": [], "extra": 1},
            "the top level is not an object of 'name' and 'rows'",
        ),
        ({"name": NAME, "rows": [_row(1, grade=_good_grade(why=3))]}, "three strings"),
        (
            {"name": NAME, "rows": [_row(1, grade=_good_grade(criteria_path=3))]},
            "three strings",
        ),
        (
            {"name": NAME, "rows": [_row(1, grade=_good_grade(verdict=3))]},
            "three strings",
        ),
    ],
)
def test_a_tampered_manifest_is_refused_by_both_tools(
    session, cooke, tmp_path, document, expected
):
    """Each row of the list breaks exactly one manifest rule."""
    _store(tmp_path).mkdir(exist_ok=True)
    _manifest_path(tmp_path).write_bytes(
        json.dumps(document, ensure_ascii=False, indent=2).encode("utf-8")
    )
    before = _tree(tmp_path)
    for call in (
        lambda: session.save_candidate(cooke, NAME),
        lambda: session.promote_best(NAME, 1),
    ):
        with pytest.raises(ValueError) as info:
            call()
        text = str(info.value)
        # mutation: the one rule this case breaks, removed from
        # _validate_manifest in turn, would let the file be read as sound
        assert text.startswith("[optic_refused] "), text
        assert f"the manifest '{MANIFEST}' cannot be read:" in text
        assert expected in text
        assert f"Fix: {READ_FIX}" in text
    assert _tree(tmp_path) == before


# --- a failed write leaves no half store -----------------------------------


def test_a_manifest_write_failure_removes_the_new_candidate(
    session, cooke, tmp_path, monkeypatch
):
    session.save_candidate(cooke, NAME)
    manifest_before = _manifest_path(tmp_path).read_bytes()
    _patch_replace(monkeypatch, {"cooke.manifest.json": (0,)})
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME)
    text = str(info.value)
    assert text.startswith("[write_failed] "), text
    # mutation: the coded-refusal pass-through deleted, which wraps the same
    # refusal twice and says its tag and its Fix: twice
    assert text.count("[write_failed]") == 1
    assert text.count("Fix:") == 1
    assert "remove or rename what blocks 'candidates/cooke.manifest.json'" in text
    assert not (_store(tmp_path) / "cooke_002.json").exists()
    assert _manifest_path(tmp_path).read_bytes() == manifest_before
    assert not list(tmp_path.rglob("*.tmp"))


def test_a_candidate_write_failure_leaves_nothing_behind(
    session, cooke, tmp_path, monkeypatch
):
    _patch_replace(monkeypatch, {"cooke_001.json": (0,)})
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME)
    assert str(info.value).startswith("[write_failed] "), str(info.value)
    assert not _store(tmp_path).exists() or list(_store(tmp_path).iterdir()) == []
    assert not list(tmp_path.rglob("*.tmp"))


def test_a_keeper_write_failure_restores_the_manifest(
    session, cooke, tmp_path, monkeypatch
):
    session.save_candidate(cooke, NAME)
    manifest_before = _manifest_path(tmp_path).read_bytes()
    _patch_replace(monkeypatch, {"BEST_cooke.json": (0,)})
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    assert text.startswith("[write_failed] "), text
    assert "The manifest was put back as it was." in text
    assert _manifest_path(tmp_path).read_bytes() == manifest_before
    assert not (tmp_path / KEEPER).exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_a_keeper_failure_says_when_the_manifest_cannot_be_put_back(
    session, cooke, tmp_path, monkeypatch
):
    session.save_candidate(cooke, NAME)
    _patch_replace(
        monkeypatch, {"BEST_cooke.json": (0,), "cooke.manifest.json": (1,)}
    )
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    assert text.startswith("[write_failed] "), text
    assert "The manifest could NOT be put back." in text


def test_a_keeper_failure_leaves_an_older_keeper_untouched(
    session, cooke, tmp_path, monkeypatch
):
    one = session.save_candidate(cooke, NAME)
    session.save_candidate(cooke, NAME, label="wide")
    session.promote_best(NAME, 1)
    kept = (tmp_path / KEEPER).read_bytes()
    assert kept == (tmp_path / one["path"]).read_bytes()
    _patch_replace(monkeypatch, {"BEST_cooke.json": (0,)})
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 2)
    assert "could NOT be put back" not in str(info.value)
    assert (tmp_path / KEEPER).read_bytes() == kept


def test_a_manifest_encoder_failure_removes_the_candidate(
    session, cooke, tmp_path, monkeypatch
):
    """Anything the manifest encoder raises is a failed write."""
    session.save_candidate(cooke, NAME)
    manifest_before = _manifest_path(tmp_path).read_bytes()

    def explode(name, rows, rel):
        raise TypeError("the encoder refused")

    monkeypatch.setattr(session_module, "_manifest_bytes", explode)
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME)
    text = str(info.value)
    # mutation: the manifest-write block catching ValueError only, which lets
    # a TypeError leave the tool uncoded and the candidate stand unrecorded
    assert text.startswith("[write_failed] "), text
    assert "Could not write 'candidates/cooke.manifest.json'" in text
    assert isinstance(info.value.__cause__, TypeError)
    assert not (_store(tmp_path) / "cooke_002.json").exists()
    assert _manifest_path(tmp_path).read_bytes() == manifest_before
    assert [row["seq"] for row in _read_manifest(tmp_path)["rows"]] == [1]
    assert not list(tmp_path.rglob("*.tmp"))


def test_a_bare_value_error_from_the_encoder_is_wrapped(
    session, cooke, tmp_path, monkeypatch
):
    """Only a coded refusal travels on; a bare ValueError is wrapped."""

    def explode(name, rows, rel):
        raise ValueError("bare")

    session.save_candidate(cooke, NAME)
    monkeypatch.setattr(session_module, "_manifest_bytes", explode)
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME)
    text = str(info.value)
    # mutation: passing any ValueError through unchanged, which would let
    # this uncoded "bare" text stand as the tool's whole refusal
    assert text.startswith("[write_failed] "), text
    assert "Could not write 'candidates/cooke.manifest.json': bare" in text
    assert not (_store(tmp_path) / "cooke_002.json").exists()


class _RefusingJson:
    """The real json module, except that its ``dumps`` raises TypeError.

    Patched in as ``session_module.json`` so a TypeError comes out of
    ``_manifest_bytes``' own ``json.dumps``, not out of a stand-in that
    replaces the function wholesale. ``loads`` and
    every other attribute reach the real module, so the manifest read of
    the promote call still parses.
    """

    def __init__(self, real):
        self._real = real

    def dumps(self, *args, **kwargs):
        raise TypeError("the encoder refused")

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_an_encoder_type_error_inside_manifest_bytes_is_wrapped_on_save(
    session, cooke, tmp_path, monkeypatch
):
    """A TypeError from json.dumps inside _manifest_bytes is a failed write."""
    monkeypatch.setattr(session_module, "json", _RefusingJson(json))
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME)
    text = str(info.value)
    # mutation: _manifest_bytes catching ValueError only. The TypeError then
    # leaves the function uncoded and save_candidate's own wrap gives word
    # for word the same refusal, so this side holds the cleanup line and the
    # promote side below kills the mutation
    assert text.startswith("[write_failed] "), text
    assert f"Could not write '{MANIFEST}'" in text
    # mutation: _manifest_bytes built without its fix (fix=None), which
    # swaps in the default [write_failed] advice about another path instead
    # of naming the manifest the tool was blocked on
    assert f"Fix: remove or rename what blocks '{MANIFEST}'" in text
    assert "the encoder refused" in text
    assert isinstance(info.value.__cause__, TypeError)
    assert not (_store(tmp_path) / "cooke_001.json").exists()
    assert not _manifest_path(tmp_path).exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_an_encoder_type_error_inside_manifest_bytes_is_wrapped_on_promote(
    session, cooke, tmp_path, monkeypatch
):
    """The same TypeError on the promote side: coded, manifest intact."""
    session.save_candidate(cooke, NAME)
    manifest_before = _manifest_path(tmp_path).read_bytes()
    monkeypatch.setattr(session_module, "json", _RefusingJson(json))
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    # mutation: _manifest_bytes catching ValueError only, which lets this
    # TypeError leave promote_best uncoded, as the call there stands outside
    # every try, and the raises above fails on the bare TypeError
    assert text.startswith("[write_failed] "), text
    assert f"Could not write '{MANIFEST}'" in text
    assert "the encoder refused" in text
    assert isinstance(info.value.__cause__, TypeError)
    assert _manifest_path(tmp_path).read_bytes() == manifest_before
    assert not (tmp_path / KEEPER).exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_a_writer_failure_that_is_not_oserror_refuses_cleanly(
    session, cooke, tmp_path, monkeypatch
):
    """The candidate writer raising RuntimeError still leaves a whole store."""

    def explode(lens, path, *args, **kwargs):
        raise RuntimeError("the writer choked")

    session.save_candidate(cooke, NAME)
    monkeypatch.setattr(session_module, "save_optiland_file", explode)
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME)
    text = str(info.value)
    # mutation: the candidate write guarded by except OSError only, which
    # lets a RuntimeError leave the tool uncoded
    assert text.startswith("[write_failed] "), text
    assert "Could not write the candidate 'candidates/cooke_002.json'" in text
    assert "the writer choked" in text
    assert not (_store(tmp_path) / "cooke_002.json").exists()
    assert not list(_store(tmp_path).glob("*.tmp"))
    assert [row["seq"] for row in _read_manifest(tmp_path)["rows"]] == [1]


def test_a_directory_at_the_keeper_name_refuses_before_the_manifest_moves(
    session, cooke, tmp_path
):
    """The keeper path is settled before the manifest records anything."""
    session.save_candidate(cooke, NAME)
    manifest_before = _manifest_path(tmp_path).read_bytes()
    (tmp_path / KEEPER).mkdir()
    keeper_fix = f"remove or rename what blocks '{KEEPER}' under the server's root"
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    # mutation: BEST resolved after the manifest was written, which would
    # leave the promotion recorded with no keeper standing
    assert text.startswith("[is_directory] "), text
    assert f"'{KEEPER}' is a directory." in text
    assert f"Fix: {keeper_fix}" in text
    assert _manifest_path(tmp_path).read_bytes() == manifest_before
    assert _read_manifest(tmp_path)["rows"][0]["promoted"] is None
    assert (tmp_path / KEEPER).is_dir()


# --- the argument checks, and nothing written ------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "a/b",
        "../x",
        "a" * 65,
        "cooke.",
        5,
        None,
        True,
        "Cooke",
        "COOKE",
        "con",
        "NUL",
        "com1",
        "lpt9",
        "cooke\n",
        "_cooke",
        "-cooke",
        "coo ke",
    ],
)
def test_a_bad_name_is_refused_and_writes_nothing(session, cooke, tmp_path, bad):
    lens = session._get(cooke)
    shape = _shape(lens)
    before = _tree(tmp_path)
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, bad)
    assert str(info.value).startswith("[bad_input] "), str(info.value)
    _assert_lens_unchanged(session, cooke, lens, shape)
    assert _tree(tmp_path) == before
    assert not _store(tmp_path).exists()


@pytest.mark.parametrize(
    "bad", ["a_b", "", "a" * 33, "A", 5, True, "a/b", "_a", "-a"]
)
def test_a_bad_label_is_refused_and_writes_nothing(session, cooke, tmp_path, bad):
    before = _tree(tmp_path)
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME, label=bad)
    assert str(info.value).startswith("[bad_input] "), str(info.value)
    assert _tree(tmp_path) == before
    assert not _store(tmp_path).exists()


def test_the_longest_name_and_label_are_accepted(session, cooke, tmp_path):
    name = "a" * 64
    saved = session.save_candidate(cooke, name, label="b" * 32)
    assert saved["seq"] == 1
    assert saved["path"] == f"candidates/{name}_001_{'b' * 32}.json"
    assert (tmp_path / saved["path"]).is_file()


@pytest.mark.parametrize(
    ("bad", "code"),
    [
        (True, "bad_input"),
        ("1", "bad_input"),
        (1.0, "bad_input"),
        (0, "out_of_range"),
        (-2, "out_of_range"),
    ],
)
def test_a_bad_parent_seq_is_refused_before_the_folder_is_made(
    session, cooke, tmp_path, bad, code
):
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME, parent_seq=bad)
    assert str(info.value).startswith(f"[{code}] "), str(info.value)
    assert not _store(tmp_path).exists()


def test_a_parent_seq_that_is_no_candidate_is_refused(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    before = _tree(tmp_path)
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME, parent_seq=9)
    text = str(info.value)
    assert text.startswith("[not_found] "), text
    assert "parent_seq 9 is not a candidate of 'cooke'" in text
    assert _tree(tmp_path) == before


def test_a_parent_seq_of_another_design_is_refused(session, cooke, tmp_path):
    session.save_candidate(cooke, "other")
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME, parent_seq=1)
    assert "parent_seq 1 is not a candidate of 'cooke'" in str(info.value)


def test_a_parent_seq_is_recorded_in_the_row(session, cooke, tmp_path):
    one = session.save_candidate(cooke, NAME)
    two = session.save_candidate(cooke, NAME, parent_seq=one["seq"])
    assert two["seq"] == 2 and two["parent_seq"] == 1
    _dumps(two)
    rows = _read_manifest(tmp_path)["rows"]
    assert [row["parent_seq"] for row in rows] == [None, 1]


@pytest.mark.parametrize(
    ("bad", "code"),
    [
        (0, "out_of_range"),
        (-1, "out_of_range"),
        (True, "bad_input"),
        ("1", "bad_input"),
        (1.0, "bad_input"),
        (None, "bad_input"),
    ],
)
def test_a_bad_seq_is_refused_before_the_store_is_read(session, tmp_path, bad, code):
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, bad)
    assert str(info.value).startswith(f"[{code}] "), str(info.value)
    assert not _store(tmp_path).exists()


@pytest.mark.parametrize("bad", ["yes", 1, 0, None, []])
def test_a_non_bool_force_is_refused(session, cooke, tmp_path, bad):
    session.save_candidate(cooke, NAME)
    before = _tree(tmp_path)
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1, force=bad, reason="x")
    assert str(info.value).startswith("[bad_input] "), str(info.value)
    assert _tree(tmp_path) == before


@pytest.mark.parametrize("bad", [5, True, [], {}])
def test_a_non_string_reason_is_refused(session, cooke, tmp_path, bad):
    session.save_candidate(cooke, NAME)
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1, reason=bad)
    assert str(info.value).startswith("[bad_input] "), str(info.value)
    assert not (tmp_path / KEEPER).exists()


@pytest.mark.parametrize(
    ("path", "code"),
    [
        ("nowhere.criteria.json", "not_found"),
        ("notes.txt", "bad_file_type"),
        (5, "bad_input"),
        ("a\x00b.json", "bad_input"),
    ],
)
def test_a_criteria_refusal_surfaces_from_the_save(
    session, cooke, tmp_path, path, code
):
    (tmp_path / "notes.txt").write_text("prose", encoding="utf-8")
    before = _tree(tmp_path)
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME, criteria_path=path)
    text = str(info.value)
    assert text.startswith(f"[{code}] "), text
    assert _tree(tmp_path) == before
    assert not _manifest_path(tmp_path).exists()


def test_an_unknown_handle_is_refused_before_anything_is_written(session, tmp_path):
    with pytest.raises(ValueError) as info:
        session.save_candidate("lens-9", NAME)
    assert str(info.value).startswith("[unknown_handle] "), str(info.value)
    assert not _store(tmp_path).exists()


def test_a_stopless_lens_is_refused_by_the_verdict_itself(session, tmp_path):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError) as info:
        session.save_candidate(handle, NAME)
    text = str(info.value)
    # mutation: the verify_lens refusal swallowed into a recorded "fail"
    assert text.startswith("[no_stop] "), text
    assert not _store(tmp_path).exists()


def test_promote_never_makes_the_store_folder(session, tmp_path):
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    assert str(info.value).startswith("[not_found] "), str(info.value)
    assert not _store(tmp_path).exists()
    assert not (tmp_path / KEEPER).exists()


def test_the_folder_is_made_only_after_every_check(session, cooke, tmp_path):
    for call in (
        lambda: session.save_candidate(cooke, "Cooke"),
        lambda: session.save_candidate(cooke, NAME, label="a_b"),
        lambda: session.save_candidate(cooke, NAME, parent_seq=0),
        lambda: session.save_candidate(cooke, NAME, parent_seq=4),
        lambda: session.save_candidate(cooke, NAME, criteria_path="none.json"),
    ):
        with pytest.raises(ValueError):
            call()
        assert not _store(tmp_path).exists()
    session.save_candidate(cooke, NAME)
    assert _store(tmp_path).is_dir()


# --- registration, annotations, and an untouched lens -----------------------


@pytest.mark.parametrize("tool", ["save_candidate", "promote_best"])
def test_the_store_tools_are_registered_with_the_store_annotations(tmp_path, tool):
    tools = asyncio.run(create_server(tmp_path).list_tools())
    (found,) = [t for t in tools if t.name == tool]
    note = found.annotations
    assert (
        note.read_only_hint,
        note.destructive_hint,
        note.idempotent_hint,
        note.open_world_hint,
    ) == (False, True, False, False)
    assert found.description == inspect.getdoc(getattr(DesignSession, tool))
    assert "Next:" not in found.description


def test_the_instructions_hold_the_candidates_paragraph_after_handles(tmp_path):
    """The Candidates paragraph stands, whole, right after Handles."""
    handles = (
        "Handles: load_lens, new_lens, copy_lens, lens_at_temperature and\n"
        'get_viewer_lens return a handle such as "lens-1"; starting_points returns\n'
        "several.\n"
        "Every other tool takes a handle. A lens lives in this session only; use\n"
        "save_lens to keep it. Work on copy_lens variants and keep the original."
    )
    candidates = (
        "Candidates: save_candidate keeps a numbered copy of a lens with its\n"
        "verify_lens and grade verdicts; promote_best copies a passing candidate to\n"
        "BEST_<name>.json, or a failing one only with force and a reason."
    )
    text = create_server(tmp_path).instructions
    # mutation: the paragraph dropped, reworded, or moved off its place right
    # after the Handles paragraph
    assert candidates in text
    assert f"{handles}\n\n{candidates}\n\n" in text


def test_saving_and_promoting_leave_the_session_lens_alone(session, cooke, tmp_path):
    lens = session._get(cooke)
    shape = _shape(lens)
    session.save_candidate(cooke, NAME)
    _assert_lens_unchanged(session, cooke, lens, shape)
    session.promote_best(NAME, 1)
    _assert_lens_unchanged(session, cooke, lens, shape)
    # mutation: the saved copy stored under the handle
    assert list(session._lenses) == [cooke]


def test_a_refusal_reaches_the_client_as_a_tool_error(tmp_path):
    server = create_server(tmp_path)
    with pytest.raises(ToolError) as info:
        asyncio.run(server.call_tool("promote_best", {"name": "Cooke", "seq": 1}))
    assert "[bad_input]" in str(info.value)


# --- the store cannot be steered, and names are strict ----------------------


def test_the_candidate_name_is_derived_from_the_row(session, cooke, tmp_path):
    saved = session.save_candidate(cooke, NAME, label="wide")
    row = _read_manifest(tmp_path)["rows"][0]
    assert row["label"] == "wide"
    (_store(tmp_path) / "cooke_001_wide.json").rename(_store(tmp_path) / "else.json")
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    assert text.startswith("[not_found] "), text
    assert saved["path"] in text
    assert "else.json" not in text


def test_a_row_cannot_lead_the_store_elsewhere(session, cooke, tmp_path):
    """A forged row cannot make a save write into the root itself."""
    session.save_candidate(cooke, NAME)
    row = _read_manifest(tmp_path)["rows"][0]
    _put_manifest(tmp_path, [_tamper(row, {"file": "../escaped.json"})])
    with pytest.raises(ValueError) as info:
        session.save_candidate(cooke, NAME)
    assert "the seven candidate keys" in str(info.value)
    assert not (tmp_path / "escaped.json").exists()


def test_a_symlink_at_the_store_folder_is_refused(tmp_path):
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _symlink(_store(tmp_path), elsewhere, target_is_directory=True)
    for call in (
        lambda: session.save_candidate(handle, NAME),
        lambda: session.promote_best(NAME, 1),
    ):
        with pytest.raises(ValueError) as info:
            call()
        text = str(info.value)
        assert text.startswith("[symlink] "), text
        assert f"Fix: {STORE_FIX}" in text
    assert _tree(elsewhere) == {}


def test_a_regular_file_at_the_store_name_is_refused_for_both_tools(tmp_path):
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    _store(tmp_path).write_text("not a folder", encoding="utf-8")
    for call in (
        lambda: session.save_candidate(handle, NAME),
        lambda: session.promote_best(NAME, 1),
    ):
        with pytest.raises(ValueError) as info:
            call()
        text = str(info.value)
        assert text.startswith("[write_failed] "), text
        assert f"Fix: {STORE_FIX}" in text


def test_a_symlink_at_a_candidate_is_refused(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    body = (_store(tmp_path) / "cooke_001.json").read_bytes()
    other = tmp_path / "other.json"
    other.write_bytes(body)
    (_store(tmp_path) / "cooke_001.json").unlink()
    _symlink(_store(tmp_path) / "cooke_001.json", other)
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    assert text.startswith("[symlink] "), text
    assert CANDIDATE in text
    assert other.read_bytes() == body


def test_a_link_is_refused_even_where_none_can_be_made(
    session, cooke, tmp_path, monkeypatch
):
    session.save_candidate(cooke, NAME)
    real = session_module._is_link
    monkeypatch.setattr(
        session_module,
        "_is_link",
        lambda path, info: path.name == "cooke_001.json" or real(path, info),
    )
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    assert str(info.value).startswith("[symlink] "), str(info.value)


def test_a_directory_at_a_candidate_is_refused(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    dead = _store(tmp_path) / "cooke_001.json"
    dead.unlink()
    dead.mkdir()
    with pytest.raises(ValueError) as info:
        session.promote_best(NAME, 1)
    text = str(info.value)
    assert text.startswith("[is_directory] "), text
    assert CANDIDATE in text


# --- the shape of what the two tools answer --------------------------------


def test_the_seq_keeps_its_digits_past_nine_hundred_and_ninety_nine(
    session, cooke, tmp_path
):
    _put_manifest(tmp_path, [_row(number) for number in range(1, 1000)])
    saved = session.save_candidate(cooke, NAME)
    assert saved["seq"] == 1000
    assert saved["path"] == "candidates/cooke_1000.json"
    assert (_store(tmp_path) / "cooke_1000.json").is_file()
    assert _read_manifest(tmp_path)["rows"][-1]["seq"] == 1000


def test_the_manifest_is_written_as_indented_json_without_escapes(
    session, cooke, tmp_path
):
    _thin(session, cooke)
    session.save_candidate(cooke, NAME)
    session.promote_best(NAME, 1, force=True, reason="der Eigentümer stimmt zu")
    raw = _manifest_path(tmp_path).read_bytes()
    assert "Eigentümer".encode("utf-8") in raw
    assert rb"\u" not in raw
    assert raw == json.dumps(
        json.loads(raw), allow_nan=False, ensure_ascii=False, indent=2
    ).encode("utf-8")
    assert raw.startswith(b'{\n  "name": "cooke",\n  "rows": [\n    {\n')


def test_promoting_two_rows_leaves_both_records(session, cooke, tmp_path):
    session.save_candidate(cooke, NAME)
    session.save_candidate(cooke, NAME)
    session.promote_best(NAME, 1, reason="the first")
    session.promote_best(NAME, 2, reason="the second")
    rows = _read_manifest(tmp_path)["rows"]
    assert [row["promoted"] for row in rows] == [
        {"forced": False, "reason": "the first"},
        {"forced": False, "reason": "the second"},
    ]


def test_the_store_never_touches_another_designs_keeper(session, cooke, tmp_path):
    session.save_candidate(cooke, "a")
    session.save_candidate(cooke, "b")
    session.promote_best("a", 1)
    assert (tmp_path / "BEST_a.json").is_file()
    assert not (tmp_path / "BEST_b.json").exists()


def test_the_store_works_under_a_root_whose_name_holds_a_space(tmp_path):
    """No path is ever built by splitting a string, so a spaced root is plain."""
    root = tmp_path / "a root with spaces"
    root.mkdir()
    session = DesignSession(root)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    saved = session.save_candidate(handle, NAME)
    assert saved["path"] == CANDIDATE
    assert (root / CANDIDATE).is_file()
    promoted = session.promote_best(NAME, 1)
    assert promoted["best_path"] == KEEPER
    assert (root / KEEPER).read_bytes() == (root / CANDIDATE).read_bytes()
    assert _read_manifest(root)["rows"][0]["sha256"] == saved["sha256"]
