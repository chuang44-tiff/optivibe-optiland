"""The read-only status tool (Blender's get_addon_status).

``status`` is the first call an agent makes. These tests pin the exact key set and value
types (nested too), the handle listing of a stopless ``new_lens()`` lens and a loaded
sample, the torch caller's result, the absence of any filesystem path, JSON safety, the
registered tool's annotations, the first instructions line, and that ``optiland.commit``
comes only from ``vcs_info.commit_id`` of the distribution's own metadata file.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import json

import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

UPSTREAM = ["load_lens", "describe_lens", "check_lens", "first_order", "analyze"]
DESIGN = [
    "status",
    "new_lens",
    "copy_lens",
    "list_samples",
    "set_system",
    "save_lens",
    "insert_surface",
    "remove_surface",
    "set_surface",
    "set_asphere",
    "image_solve",
    "scale_lens",
    "build_lens",
    "verify_lens",
    "evaluate",
    "grade",
    "render_layout",
    "optimize",
    "ramp_aperture",
    "save_candidate",
    "promote_best",
    "find_glasses",
    "tolerance_sensitivity",
    "tolerance_monte_carlo",
    "tolerance_inverse",
    "lens_at_temperature",
    "get_viewer_lens",
    "open_viewer",
    "setup_viewer_optimizer",
    "set_zoom",
    "starting_points",
]
TOP_KEYS = {
    "server",
    "optiland",
    "mcp",
    "compute_backend",
    "handles",
    "worker",
    "jobs",
    "gui_viewer",
    "persistence",
}
FAKE_COMMIT = "0123456789abcdef0123456789abcdef01234567"
FAKE_URL = "file:///D:/not/a/real/optiland-checkout"


def _strings(value):
    """Yield every string in a nested JSON-shaped value, keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)


def _fake_direct_url(monkeypatch, payload):
    """Make optiland's distribution report ``payload`` as direct_url.json.

    Patches the ``distribution`` name the session module looks up, so the
    fake is the seam ``_optiland_commit`` reads through; the three version
    lookups go on using the real importlib.metadata.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        payload: What ``read_text("direct_url.json")`` returns, or an
            exception to raise.
    """

    class FakeDistribution:
        """A stand-in distribution serving one canned direct_url.json."""

        def read_text(self, filename):
            """Serve the canned payload; anything else is a test bug."""
            assert filename == "direct_url.json"
            if isinstance(payload, BaseException):
                raise payload
            return payload

    def fake(name):
        assert name == "optiland"
        return FakeDistribution()

    monkeypatch.setattr(session_module, "distribution", fake)


def test_status_exact_keys_and_types(tmp_path):
    session = DesignSession(tmp_path)
    result = session.status()
    assert set(result) == TOP_KEYS
    assert set(result["server"]) == {"name", "version"}
    assert result["server"]["name"] == "optivibe-optiland"
    assert isinstance(result["server"]["version"], str)
    assert result["server"]["version"] == importlib.metadata.version(
        "optivibe-optiland"
    )
    assert set(result["optiland"]) == {"version", "commit"}
    assert result["optiland"]["version"] == importlib.metadata.version("optiland")
    assert isinstance(result["optiland"]["commit"], str | None)
    assert set(result["mcp"]) == {"version"}
    assert result["mcp"]["version"] == importlib.metadata.version("mcp")
    assert result["compute_backend"] == "numpy"
    assert isinstance(result["compute_backend"], str)
    assert result["handles"] == [] and type(result["handles"]) is list
    assert result["worker"] == {"state": "not_started"}
    assert isinstance(result["worker"]["state"], str)
    assert result["jobs"] == [] and type(result["jobs"]) is list
    assert result["gui_viewer"] == {"connected": False}
    assert result["gui_viewer"]["connected"] is False
    assert result["persistence"] == "in_memory_only"


def test_status_lists_a_new_lens_and_a_loaded_sample(tmp_path):
    session = DesignSession(tmp_path)
    made = session.new_lens()["handle"]  # stopless: two surfaces, no stop
    loaded = session.load_lens(sample="CookeTriplet")["handle"]
    handles = session.status()["handles"]
    assert [entry["handle"] for entry in handles] == [made, loaded]
    assert all(set(entry) == {"handle", "num_surfaces", "name"} for entry in handles)
    assert handles[0]["num_surfaces"] == 2
    assert handles[1]["num_surfaces"] == 8
    for entry in handles:
        assert type(entry["num_surfaces"]) is int
        assert entry["name"] is None  # new_lens names nothing; so does the sample
    session._get(made).name = "Variant B"
    assert session.status()["handles"][0]["name"] == "Variant B"
    session._get(made).name = ""
    assert session.status()["handles"][0]["name"] is None
    session._get(made).name = 17
    assert session.status()["handles"][0]["name"] is None


def test_status_lists_ten_handles_in_insertion_order(tmp_path):
    """Insertion order, not lexicographic: with ten handles, "lens-10" comes
    after "lens-9", where a sorted listing would put it second."""
    session = DesignSession(tmp_path)
    made = [session.new_lens()["handle"] for _ in range(10)]
    assert made == [f"lens-{i}" for i in range(1, 11)]
    listed = [entry["handle"] for entry in session.status()["handles"]]
    assert listed == made


def test_status_same_dict_under_a_torch_caller(tmp_path):
    """A torch caller gets the very same dict, and torch is still set after.

    compute_backend says "numpy" whichever backend the process runs, so the
    torch/NumPy result-equality rule holds; the backend is put
    back by ``_exclusive``, and the test restores it in ``finally``.
    """
    if "torch" not in be.list_available_backends():
        pytest.skip("PyTorch is not installed")
    session = DesignSession(tmp_path)
    session.new_lens()
    session.load_lens(sample="CookeTriplet")
    numpy_call = session.status()
    be.set_backend("torch")
    try:
        assert be.get_backend() == "torch"
        assert session.status() == numpy_call
        assert session.status()["compute_backend"] == "numpy"
        assert be.get_backend() == "torch"
    finally:
        be.set_backend("numpy")


def test_status_names_no_path_of_the_root(tmp_path):
    """No string in the result contains the root, in either spelling.

    A lens saved under the root and loaded back from its file is listed too:
    the load chain is where a name could grow a path, and ``as_posix()`` is
    the spelling a Windows backslash check alone would miss.
    """
    session = DesignSession(tmp_path)
    session.new_lens()
    session.load_lens(sample="CookeTriplet")
    handle = session.new_lens()["handle"]
    session.save_lens(handle, "saved.json")
    session.load_lens(path="saved.json")
    result = session.status()
    spellings = (
        str(tmp_path),
        str(tmp_path.resolve()),
        tmp_path.as_posix(),
        tmp_path.resolve().as_posix(),
    )
    assert all(spelling != "" for spelling in spellings)
    for text in _strings(result):
        for spelling in spellings:
            assert spelling not in text
    blob = json.dumps(result)
    for spelling in spellings:
        assert spelling not in blob
    assert [entry["handle"] for entry in result["handles"]] == [
        "lens-1",
        "lens-2",
        "lens-3",
        "lens-4",
    ]


def test_status_is_json_strict(tmp_path):
    session = DesignSession(tmp_path)
    session.new_lens()
    session.load_lens(sample="CookeTriplet")
    json.dumps(session.status(), allow_nan=False)


def test_status_registered_first_with_its_own_annotations(tmp_path):
    tools = asyncio.run(create_server(tmp_path).list_tools())
    assert [tool.name for tool in tools] == UPSTREAM + DESIGN
    (tool,) = [t for t in tools if t.name == "status"]
    note = tool.annotations
    assert note is not None
    assert note.read_only_hint is True
    assert note.idempotent_hint is True
    assert note.open_world_hint is False
    assert note.destructive_hint is not True
    assert tool.input_schema.get("required", []) == []


def test_instructions_open_with_the_status_line(tmp_path):
    text = create_server(tmp_path).instructions
    assert text.startswith("Call status once at the start.")
    first, _, rest = text.partition("\n")
    assert first == "Call status once at the start."
    # the start-up recipe is the second line, Optiland's own lead third.
    second, _, rest = rest.partition("\n")
    assert second == (
        "If status lists no handle, start with load_lens, new_lens or "
        "list_samples; then describe_lens."
    )
    assert rest.startswith("Optiland design server. Build, check and save lenses")


def test_commit_reader_uses_only_vcs_info(tmp_path, monkeypatch):
    session = DesignSession(tmp_path)
    record = {
        "url": FAKE_URL,
        "vcs_info": {
            "vcs": "git",
            "commit_id": FAKE_COMMIT,
            "requested_revision": "main",  # never the commit: a reader that
            # fell back to it (or to "vcs") would fail the tests below
        },
    }
    _fake_direct_url(monkeypatch, json.dumps(record))
    result = session.status()
    assert result["optiland"]["commit"] == FAKE_COMMIT
    blob = json.dumps(result)
    assert FAKE_URL not in blob
    for text in _strings(result):
        assert FAKE_URL not in text
        assert "not/a/real" not in text


def test_commit_reader_falls_back_to_none(tmp_path, monkeypatch):
    session = DesignSession(tmp_path)
    for payload in (
        None,  # the file is not there
        FileNotFoundError("direct_url.json"),  # or its read fails
        importlib.metadata.PackageNotFoundError("optiland"),  # or it is gone
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
        "{not json",  # present but not JSON
        "[]",  # JSON, but not an object
        "null",  # nor even anything with a .get
        json.dumps({"url": FAKE_URL}),  # no vcs_info at all
        json.dumps({"url": FAKE_URL, "vcs_info": []}),  # vcs_info not an object
        json.dumps({"vcs_info": {"commit_id": 17}}),  # commit_id not a string
        json.dumps({"vcs_info": {"commit_id": None}}),  # or missing
        # sibling PEP 610 fields only: never a stand-in for commit_id
        json.dumps({"url": FAKE_URL, "vcs_info": {"vcs": "git", "requested_revision": "main"}}),
    ):
        _fake_direct_url(monkeypatch, payload)
        result = session.status()
        assert result["optiland"]["commit"] is None, payload
        assert FAKE_URL not in json.dumps(result)


def test_commit_reader_returns_any_present_string(tmp_path, monkeypatch):
    # if the file parses and carries vcs_info.commit_id, THAT
    # string is returned -- even a strange one; only a missing or non-str
    # value falls back to None (the None case is in the test above).
    session = DesignSession(tmp_path)
    _fake_direct_url(monkeypatch, json.dumps({"vcs_info": {"commit_id": ""}}))
    assert session.status()["optiland"]["commit"] == ""
    _fake_direct_url(monkeypatch, json.dumps({"vcs_info": {"commit_id": " x "}}))
    assert session.status()["optiland"]["commit"] == " x "


def test_commit_reader_survives_a_gone_distribution(tmp_path, monkeypatch):
    """The whole distribution can be missing, not just its direct_url.json.

    The ``distribution("optiland")`` lookup itself may raise
    ``PackageNotFoundError`` in an environment without optiland metadata: it
    must sit inside the reader's guard, so ``status`` still answers with a
    null commit rather than crashing.
    """

    def gone(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(session_module, "distribution", gone)
    session = DesignSession(tmp_path)
    result = session.status()
    assert result["optiland"]["commit"] is None
    json.dumps(result, allow_nan=False)


def test_status_versions_are_none_when_metadata_is_unreadable(tmp_path, monkeypatch):
    """A damaged environment whose metadata cannot be read gives nulls.

    ``version()`` may raise ``OSError`` (an unreadable dist-info) or
    ``ValueError`` (corrupt text, e.g. ``UnicodeDecodeError``) where a missing
    package raises ``PackageNotFoundError``: all three answer with a null
    version and the full dict, not an uncoded exception.
    """
    for error in (
        OSError(5, "Input/output error"),
        ValueError("not a version"),
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
    ):

        def broken(name, error=error):
            raise error

        monkeypatch.setattr(session_module, "version", broken)
        session = DesignSession(tmp_path)
        result = session.status()
        assert set(result) == TOP_KEYS
        assert result["server"] == {"name": "optivibe-optiland", "version": None}
        assert result["optiland"]["version"] is None
        assert result["mcp"] == {"version": None}
        json.dumps(result, allow_nan=False)


def test_status_through_call_tool(tmp_path):
    server = create_server(tmp_path)
    created = asyncio.run(server.call_tool("new_lens", {}))
    assert created.is_error is False
    handle = created.structured_content["handle"]
    result = asyncio.run(server.call_tool("status", {}))
    assert result.is_error is False
    # the server adds its clock to the session's answer
    assert set(result.structured_content) == TOP_KEYS | {"server_minutes"}
    # the MCP tool reports the server's own session, not a fresh one: the
    # handle just made over MCP is listed, with the two surfaces it was given
    assert [entry["handle"] for entry in result.structured_content["handles"]] == [
        handle
    ]
    assert result.structured_content["handles"][0]["num_surfaces"] == 2
    assert result.structured_content["server"]["name"] == "optivibe-optiland"
    json.dumps(result.structured_content, allow_nan=False)


def test_status_versions_are_none_when_metadata_is_gone(tmp_path, monkeypatch):
    """A distribution whose metadata cannot be found gives a null version.

    The whole dict must still be there and JSON-safe; only the version
    strings turn into None.
    """

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(session_module, "version", missing)
    session = DesignSession(tmp_path)
    session.new_lens()
    result = session.status()
    assert set(result) == TOP_KEYS
    assert result["server"] == {"name": "optivibe-optiland", "version": None}
    assert set(result["optiland"]) == {"version", "commit"}
    assert result["optiland"]["version"] is None
    assert result["mcp"] == {"version": None}
    json.dumps(result, allow_nan=False)
