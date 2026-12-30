"""A distance sent as text counts as its number.

Five arguments are declared ``float | str``, and the rows of ``build_lens``
are free dicts, so what a client writes in quotes reaches the session as text.
"""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from optivibe_optiland import server as srv  # noqa: E402
from optivibe_optiland.session import _length  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

ROWS = [
    {"radius": 30.0, "thickness": 4.0, "material": "N-BK7", "is_stop": True},
    {"radius": -50.0, "thickness": 40.0, "material": "air"},
]


def _insert(key, value):
    given = {"radius": 20.0, "thickness": 2.0, key: value}
    return "insert_surface", {"index": 1, "material": "air", **given}


def _set(index, key, value):
    return "set_surface", {"index": index, key: value}


def _row(key, value):
    return "build_lens", {"surfaces": [{**ROWS[0], key: value}, ROWS[1]]}


def _object(value):
    return "build_lens", {"surfaces": ROWS, "object_distance": value}


# How the value is sent, the name a refusal gives it, and where it is read back.
CASES = [
    pytest.param(
        lambda v: _insert("radius", v), "radius", 1, "radius", id="insert-radius"
    ),
    pytest.param(
        lambda v: _insert("thickness", v),
        "thickness",
        1,
        "thickness",
        id="insert-thickness",
    ),
    pytest.param(
        lambda v: _set(1, "radius", v), "radius", 1, "radius", id="set-radius"
    ),
    pytest.param(
        lambda v: _set(1, "thickness", v), "thickness", 1, "thickness", id="set-gap"
    ),
    pytest.param(
        lambda v: _set(0, "thickness", v), "thickness", 0, "thickness", id="set-object"
    ),
    pytest.param(_object, "object_distance", 0, "thickness", id="build-object"),
    pytest.param(
        lambda v: _row("radius", v), "surfaces[0].radius", 1, "radius", id="row-radius"
    ),
    pytest.param(
        lambda v: _row("thickness", v),
        "surfaces[0].thickness",
        1,
        "thickness",
        id="row-thickness",
    ),
]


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


def _answer(result):
    """A successful result without the handle."""
    assert not result.is_error, result.content[0].text
    data = result.structured_content or json.loads(result.content[0].text)
    return {key: value for key, value in data.items() if key != "handle"}


@pytest.mark.parametrize(("send", "name", "surface", "key"), CASES)
def test_the_text_of_a_number_is_that_number(tmp_path, send, name, surface, key):
    async def steps(call, load):
        results, again = [], None
        for file, value in (("text.json", " 12.5 "), ("number.json", 12.5)):
            handle = await load()
            tool, arguments = send(value)
            results.append(await call(tool, handle=handle, **arguments))
            await call("save_lens", handle=handle, path=file)
        if tool != "insert_surface":  # which adds a surface each time
            tool, arguments = send(" 12.5 ")
            again = await call(tool, handle=handle, **arguments)
        return results, again

    (text, number), again = _talk(tmp_path, steps)
    assert _answer(text) == _answer(number)
    read = _answer(text)["readback"]["surfaces"][surface][key]
    assert type(read) is float and read == 12.5
    saved = (tmp_path / "number.json").read_bytes()
    assert (tmp_path / "text.json").read_bytes() == saved
    if again is not None:
        assert again.is_error
        assert "[no_effect]" in again.content[0].text


@pytest.mark.parametrize("allow_infinite", [False, True])
@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("300", 300.0),
        (" 300 ", 300.0),
        ("\t3\n", 3.0),
        ("-12.5", -12.5),
        ("1e3", 1000.0),
        ("1E+3", 1000.0),
        ("1e-3", 0.001),
        ("+5", 5.0),
        (".5", 0.5),
        ("-.5", -0.5),
        ("5.", 5.0),
        ("0", 0.0),
    ],
)
def test_the_plain_forms_of_a_number(text, number, allow_infinite):
    read = _length("x", text, allow_infinite=allow_infinite)
    assert type(read) is float and read == number


def _refusal(text, allow_infinite):
    with pytest.raises(ValueError) as caught:
        _length("thickness", text, allow_infinite=allow_infinite)
    return str(caught.value)


def _general(allow_infinite):
    fix = "send a plain number in mm, such as 12.5, without a unit"
    return fix + ', or "Infinity"' if allow_infinite else fix


@pytest.mark.parametrize("allow_infinite", [False, True])
@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "300 mm",
        "300 cm",
        "nan",
        "inf",
        "infinity",
        "-infinity",
        " Infinity ",
        " -Infinity ",
        "+Infinity",
        "1_000",
        "0x10",
        "3,5",
        "1 000",
        "--5",
        ".",
        "1e",
        "1.2.3",
        "true",
        "\u0663\u0660\u0660",
        "\u00a0300",
    ],
)
def test_other_text_is_not_a_number(text, allow_infinite):
    message = _refusal(text, allow_infinite)
    or_infinity = ", or the string 'Infinity'" if allow_infinite else ""
    assert message.startswith(
        f"[bad_input] thickness must be a number{or_infinity}, got {text!r}. Fix: "
    )
    rest = message.replace(repr(text), "")
    assert ("Infinity" in rest) is allow_infinite
    assert "-Infinity" not in rest


@pytest.mark.parametrize(("send", "name", "surface", "key"), CASES)
def test_a_client_is_told_to_leave_the_unit_out(tmp_path, send, name, surface, key):
    async def steps(call, load):
        handle = await load()
        await call("save_lens", handle=handle, path="before.json")
        tool, arguments = send("300 mm")
        refused = await call(tool, handle=handle, **arguments)
        await call("save_lens", handle=handle, path="after.json")
        return refused

    refused = _talk(tmp_path, steps)
    assert refused.is_error
    text = refused.content[0].text
    assert f"[bad_input] {name} must be a number" in text
    assert text.endswith("got '300 mm'. Fix: send 300, without the unit")
    before = (tmp_path / "before.json").read_bytes()
    assert (tmp_path / "after.json").read_bytes() == before


TOO_LARGE = ["1e999", "-1e999", "1e999 mm"]


@pytest.mark.parametrize("allow_infinite", [False, True])
@pytest.mark.parametrize("text", TOO_LARGE)
def test_a_number_too_large_for_a_float_is_not_infinity(text, allow_infinite):
    assert _refusal(text, allow_infinite) == (
        "[out_of_range] thickness is too large to be a number. "
        f"Fix: {_general(allow_infinite)}"
    )


@pytest.mark.parametrize(
    ("tool", "arguments", "name"),
    [
        ("set_surface", {"index": 1}, "radius"),
        ("build_lens", {"surfaces": ROWS}, "object_distance"),
        ("set_surface", {"index": 0}, "thickness"),
    ],
    ids=["radius", "build-object", "set-object"],
)
def test_a_client_cannot_overflow_into_infinity(tmp_path, tool, arguments, name):
    async def steps(call, load):
        handle = await load()
        await call("save_lens", handle=handle, path="before.json")
        refused = [
            await call(tool, handle=handle, **arguments, **{name: text})
            for text in TOO_LARGE
        ]
        await call("save_lens", handle=handle, path="after.json")
        return refused

    for refused in _talk(tmp_path, steps):
        assert refused.is_error
        assert refused.content[0].text.endswith(
            f"[out_of_range] {name} is too large to be a number. "
            f"Fix: {_general(True)}"
        )
    before = (tmp_path / "before.json").read_bytes()
    assert (tmp_path / "after.json").read_bytes() == before


@pytest.mark.parametrize("allow_infinite", [False, True])
@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("300 mm", "300"),
        ("300mm", "300"),
        (" +300 MM ", "300"),
        (".5 mm", "0.5"),
        ("-737.7847 mm", "-737.7847"),
        ("-0 mm", "0"),
    ],
)
def test_the_fix_for_millimetres_gives_the_number(text, number, allow_infinite):
    fix = _refusal(text, allow_infinite).split(" Fix: ")[1]
    assert fix == f"send {number}, without the unit"


@pytest.mark.parametrize("allow_infinite", [False, True])
@pytest.mark.parametrize(
    "text",
    ["300 cm", "3,5", "1 000", "3,5 mm", "1 000 mm", "foo mm", "300 mmm", "300 mm/s"],
)
def test_no_number_is_proposed_for_other_text(text, allow_infinite):
    fix = _refusal(text, allow_infinite).split(" Fix: ")[1]
    assert fix == _general(allow_infinite)
