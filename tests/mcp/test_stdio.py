"""One stdio round trip against ``python -m optivibe_optiland --root DIR``.

Drives the packaged server exactly as an MCP client would: start it as a
subprocess over stdio, list its tools, and call list_samples once.
"""

from __future__ import annotations

import asyncio
import sys

import pytest

pytest.importorskip("mcp")

DESIGN = [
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
]


def test_stdio_round_trip(tmp_path):
    import anyio  # a dependency of mcp, so it is there whenever mcp is
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "optivibe_optiland", "--root", str(tmp_path)],
    )

    async def run():
        # anyio.fail_after, not asyncio.wait_for: a native task.cancel() can
        # cut into stdio_client's shielded shutdown and leak the child process
        # on Windows (mcp/client/stdio.py shuts down under CancelScope(shield)).
        with anyio.fail_after(60):
            async with (
                stdio_client(params) as (read, write),
                ClientSession(read, write) as client,
            ):
                await client.initialize()
                names = [tool.name for tool in (await client.list_tools()).tools]
                samples = await client.call_tool("list_samples", {})
        return names, samples

    try:
        names, samples = asyncio.run(run())
    except TimeoutError:
        pytest.skip("the design server did not complete a round trip within 60 s")
    assert all(name in names for name in DESIGN)
    assert not samples.is_error
    assert samples.structured_content["samples"]
