"""True and false are not numbers, over MCP too.

The SDK turns ``true`` into 1 and ``false`` into 0 for every number argument
before the tool runs; the guard put on at registration refuses both.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import typing
from typing import Annotated, Any, Literal

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402
from mcp.server.mcpserver.tools.base import Tool  # noqa: E402
from pydantic import BaseModel, ValidationError  # noqa: E402

from optivibe_optiland import server as srv  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

NUMBERS = {"number", "integer"}


def _registered(server):
    """The server's tools with their argument models (the SDK's own list)."""
    return server._tool_manager.list_tools()


def _types(node):
    """Every JSON type named anywhere in a schema node."""
    if isinstance(node, list):
        return set().union(*map(_types, node)) if node else set()
    if not isinstance(node, dict):
        return set()
    found = set()
    for key, value in node.items():
        if key == "type" and isinstance(value, str | list):
            found |= {value} if isinstance(value, str) else set(value)
        elif key not in ("default", "title", "description"):
            found |= _types(value)
    return found


def _has_ref(node):
    """Whether a key ``$ref`` sits anywhere in a schema node."""
    if isinstance(node, list):
        return any(map(_has_ref, node))
    if not isinstance(node, dict):
        return False
    return "$ref" in node or any(
        _has_ref(value)
        for key, value in node.items()
        if key not in ("default", "title", "description")
    )


def _shapes(node, value):
    """``value`` placed at every spot of the schema that takes a number."""
    found = []
    for key in ("anyOf", "oneOf", "allOf"):
        for branch in node.get(key, []):
            found += _shapes(branch, value)
    kind = node.get("type")
    if kind in NUMBERS:
        found.append(value)
    elif kind == "array":
        for item in [node.get("items"), *node.get("prefixItems", [])]:
            if isinstance(item, dict):
                found += [[shape] for shape in _shapes(item, value)]
    elif kind == "object":
        inner = [node.get("additionalProperties")]
        inner += node.get("properties", {}).values()
        for item in inner:
            if isinstance(item, dict):
                found += [{"1": shape} for shape in _shapes(item, value)]
    return found


def _refused(tool, name, probe):
    """Assert the argument layer alone refuses ``probe`` with our own text."""
    with pytest.raises(ValidationError) as caught:
        tool.fn_metadata.validate_arguments({name: probe})
    ours = [e["msg"] for e in caught.value.errors() if e["loc"] == (name,)]
    where = f"{tool.name}.{name} = {probe!r}: {caught.value}"
    assert any("[bad_input]" in msg and name in msg for msg in ours), where
    return ours[0]


def _sweep(tools):
    """Probe every number argument of ``tools``; return the ones met."""
    met = set()
    for tool in tools:
        for name, node in tool.parameters.get("properties", {}).items():
            if _has_ref(node):
                pytest.fail(f"{tool.name}.{name}: extend this sweep for $ref")
            types = _types(node)
            if not types & NUMBERS:
                continue
            assert "boolean" not in types, f"{tool.name}.{name} takes both kinds"
            shapes = [_shapes(node, value) for value in (True, False)]
            assert shapes[0], f"{tool.name}.{name}: no shape for {node}"
            for probe in shapes[0] + shapes[1]:
                _refused(tool, name, probe)
            met.add(f"{tool.name}.{name}")
    return met


def test_no_number_argument_of_any_tool_takes_true_or_false(tmp_path):
    met = _sweep(_registered(srv.create_server(tmp_path)))
    assert met >= {
        "analyze.num_rings",
        "set_system.fields",
        "set_system.vignetting",
        "optimize.floors",
        "lens_at_temperature.medium_cte",
        "render_layout.num_rays",
    }


def test_the_guard_changes_no_schema_and_no_description(tmp_path):
    server = srv.create_server(tmp_path)
    session = DesignSession(tmp_path)
    tools = _registered(server)
    for tool in tools:
        raw = (
            srv._layout_tool(session)
            if tool.name == "render_layout"
            else getattr(session, tool.name)
        )
        plain = Tool.from_function(raw)
        assert tool.parameters == plain.parameters, tool.name
        assert tool.output_schema == plain.output_schema, tool.name
        said = inspect.cleandoc(plain.description)
        if tool.name in srv._MINUTES_NOTES:  # the server adds its clock's paragraph
            said += "\n\n" + srv._MINUTES_NOTES[tool.name]
        assert tool.description == said, tool.name
    (layout,) = [t for t in tools if t.name == "render_layout"]
    assert layout.output_schema is None
    assert layout.description == inspect.getdoc(DesignSession.render_layout)

    async def run():
        loaded = await server.call_tool("load_lens", {"sample": "CookeTriplet"})
        handle = loaded.structured_content["handle"]
        return await server.call_tool("render_layout", {"handle": handle})

    result = asyncio.run(run())
    assert [c.type for c in result.content] == ["text", "image"]


def _talk(tmp_path, steps):
    """Run ``steps(call, load)`` against the server through a client in memory."""

    async def run():
        async with Client(srv.create_server(tmp_path)) as client:

            async def call(tool, **arguments):
                return await client.call_tool(tool, arguments)

            async def load():
                loaded = await call("load_lens", sample="CookeTriplet")
                return loaded.structured_content["handle"]

            return await steps(call, load)

    return asyncio.run(run())


@pytest.mark.parametrize(
    ("tool", "arguments", "name", "said"),
    [
        ("scale_lens", {"efl": True}, "efl", "true"),
        ("scale_lens", {"efl": False}, "efl", "false"),
        ("set_surface", {"index": 1, "thickness": True}, "thickness", "true"),
        ("set_surface", {"index": 1, "radius": True}, "radius", "true"),
        ("set_surface", {"index": 1, "conic": True}, "conic", "true"),
    ],
)
def test_a_client_reads_the_refusal_and_the_lens_is_untouched(
    tmp_path, tool, arguments, name, said
):
    async def steps(call, load):
        handle = await load()
        await call("save_lens", handle=handle, path="before.json")
        refused = await call(tool, handle=handle, **arguments)
        await call("save_lens", handle=handle, path="after.json")
        return refused

    refused = _talk(tmp_path, steps)
    assert refused.is_error
    text = refused.content[0].text
    assert f"[bad_input] {name} must be a number, got {said}. Fix: " in text
    before = (tmp_path / "before.json").read_bytes()
    assert (tmp_path / "after.json").read_bytes() == before


def _answer(result):
    """A successful result without the handle, with the picture if it has one."""
    assert not result.is_error, result.content[0].text
    data = result.structured_content or {}
    if not data:
        data = json.loads(result.content[0].text)
    data.pop("handle", None)
    return data, [c.data for c in result.content if c.type == "image"]


@pytest.mark.parametrize(
    ("tool", "sent", "plain"),
    [
        ("scale_lens", {"efl": "80"}, {"efl": 80}),
        ("render_layout", {"num_rays": 3.0}, {"num_rays": 3}),
        ("render_layout", {"fields": "[0, 1]"}, {"fields": [0, 1]}),
    ],
)
def test_other_conversions_go_on_as_before(tmp_path, tool, sent, plain):
    async def steps(call, load):
        results = []
        for arguments in (sent, plain):
            results.append(await call(tool, handle=await load(), **arguments))
        return results

    first, second = _talk(tmp_path, steps)
    assert _answer(first) == _answer(second)


def test_what_means_what_it_says_is_still_accepted(tmp_path):
    async def steps(call, load):
        handle = await load()
        return [
            await call("set_surface", handle=handle, index=1, radius="Infinity"),
            await call(
                "set_surface", handle=handle, index=2, thickness=4.0, conic=None
            ),
            await call("set_surface", handle=handle, index=2, is_stop=True),
            await call(
                "optimize",
                handle=await load(),
                variables=[{"type": "radius", "surface": 1}],
                operands=[{"name": "f2", "target": 50.0}],
                dry_run=True,
            ),
        ]

    for result in _talk(tmp_path, steps):
        assert not result.is_error, result.content[0].text


def test_a_boolean_inside_a_text_or_a_tuple_is_refused(tmp_path):
    async def steps(call, load):
        return await call("render_layout", handle=await load(), fields="[0, true]")

    refused = _talk(tmp_path, steps)
    assert refused.is_error
    assert "[bad_input] fields takes numbers, not true or false" in (
        refused.content[0].text
    )
    tools = {t.name: t for t in _registered(srv.create_server(tmp_path))}
    _refused(tools["render_layout"], "fields", (0, True))


def test_a_tolerance_row_keeps_the_session_s_own_refusal(tmp_path):
    async def steps(call, load):
        return await call(
            "tolerance_sensitivity",
            handle=await load(),
            operands=[{"type": "rms_spot_size", "Hx": 0, "Hy": 0}],
            tolerances=[{"type": "radius", "surface": 1, "limit": True}],
        )

    refused = _talk(tmp_path, steps)
    assert refused.is_error
    assert "tolerances[0].limit must be a number" in refused.content[0].text


def test_a_long_value_is_cut_to_80_characters(tmp_path):
    tools = {t.name: t for t in _registered(srv.create_server(tmp_path))}
    message = _refused(tools["set_system"], "fields", [1.5] * 99 + [True])
    quoted = message.split("got ", 1)[1].split(" Fix: ", 1)[0]
    assert len(quoted) == 80
    assert quoted.startswith("[1.5, 1.5, ")
    assert quoted.endswith("...")


@pytest.mark.parametrize(
    ("annotation", "guarded"),
    [
        (dict[int, str], False),
        (Literal[1, 2], False),
        (bool | float, False),
        (list[Any], False),
        (float | dict[str, Any], False),
        (Annotated[str, int], False),
        (Annotated[float, "x"], True),
        (dict[str, list[int]], True),
        (tuple[int, float], True),
        (float | dict, False),
        (float | list, False),
        (int | tuple, False),
        (float | typing.Dict, False),  # noqa: UP006
        (float | typing.List, False),  # noqa: UP006
        (int | typing.Tuple, False),  # noqa: UP006
        (float | tuple[()], True),
    ],
)
def test_which_annotations_are_guarded(annotation, guarded):
    def probe(value=None):
        """A tool nothing has today."""

    probe.__annotations__ = {"value": annotation}
    signature = inspect.signature(srv._as_tool(probe), eval_str=True)
    changed = signature.parameters["value"].annotation != annotation
    assert changed is guarded


def _made_up(name, annotation):
    """A registered tool with one argument of the given annotation."""

    def probe(**arguments):
        """A tool nothing has today."""

    probe.__signature__ = inspect.Signature(
        [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, annotation=annotation)]
    )
    return Tool.from_function(srv._as_tool(probe))


@pytest.mark.parametrize(
    ("tool", "name", "probe", "said"),
    [
        ("render_layout", "fields", [0, True], "[0, true]"),
        ("render_layout", "fields", (0, True), "[0, true]"),
        ("optimize", "floors", {"min_edge_glass": True}, '{"min_edge_glass": true}'),
    ],
)
def test_the_refusal_of_a_list_or_a_dict_quotes_it(tmp_path, tool, name, probe, said):
    tools = {t.name: t for t in _registered(srv.create_server(tmp_path))}
    message = _refused(tools[tool], name, probe)
    ours = f"[bad_input] {name} takes numbers, not true or false, got {said}. Fix: "
    assert ours in message


@pytest.mark.parametrize(
    ("tool", "arguments", "name", "said"),
    [
        ("optimize", {"variables": [], "floors": False}, "floors", "false"),
        ("render_layout", {"fields": True}, "fields", "true"),
    ],
)
def test_a_bare_bool_is_not_told_to_be_a_number_where_none_is_taken(
    tmp_path, tool, arguments, name, said
):
    async def steps(call, load):
        return await call(tool, handle=await load(), **arguments)

    refused = _talk(tmp_path, steps)
    assert refused.is_error
    ours = f"[bad_input] {name} takes numbers, not true or false, got {said}. Fix: "
    assert ours in refused.content[0].text


@pytest.mark.parametrize(
    ("annotation", "sentence"),
    [
        (list[float] | None, "takes numbers, not true or false"),
        (Annotated[float, "x"] | None, "must be a number"),
        (int | None, "must be a number"),
        (Annotated[float | None, "x"], "must be a number"),
        (typing.Union[int, None], "must be a number"),  # noqa: UP007
    ],
)
def test_which_annotations_take_a_bare_number(annotation, sentence):
    message = _refused(_made_up("value", annotation), "value", True)
    assert f"[bad_input] value {sentence}, got true. Fix: " in message


def test_the_refusal_names_the_argument_the_client_sent():
    # The SDK renames ``copy`` to ``field_copy`` inside its argument model.
    tool = _made_up("copy", float)
    # the control: without the rename this test would show nothing
    assert "field_copy" in tool.fn_metadata.arg_model.model_fields
    message = _refused(tool, "copy", True)
    assert "[bad_input] copy must be a number, got true. Fix: " in message


class _Model(BaseModel):
    number: float


def test_the_sweep_does_not_pass_over_a_ref():
    with pytest.raises(pytest.fail.Exception) as caught:
        _sweep([_made_up("value", float | _Model)])
    assert str(caught.value) == "probe.value: extend this sweep for $ref"


def test_a_list_given_where_a_number_also_fits_is_quoted_as_a_list():
    # mutation: ``and isinstance(value, bool)`` dropped, so the list is told it
    # must be a number
    message = _refused(_made_up("value", float | list[float]), "value", [True])
    ours = "[bad_input] value takes numbers, not true or false, got [true]. Fix: "
    assert ours in message
