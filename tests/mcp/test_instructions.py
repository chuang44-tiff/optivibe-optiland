"""The instructions carry the workflow; descriptions are contracts.

A tool's description has no "Next:" line; what comes next stands in the skill. A tool's
MCP description is its session docstring, unchanged; the design workflow lives in the
skill and the instructions, and state-specific advice comes back in the ``fix``. These
tests pin the closed 41-name tool list against the instructions (whole words, any case),
the instructions' refusal list against the ``Refusal`` enum exactly, every registered
description against its docstring with no "Next:" in sight, and the start-up recipe as
the instructions' second line. The mutations they must catch: a ``description=``
override on one tool; "Optimize" (capitalised) in the instructions; dropping "symlink"
or "no_effect" from the refusal list; adding a code that is not a ``Refusal`` member.
"""

from __future__ import annotations

import asyncio
import inspect
import re
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from optivibe_optiland.refusals import Refusal  # noqa: E402
from optivibe_optiland.server import (  # noqa: E402
    _DESIGN_TOOLS,
    _MINUTES_NOTES,
    _START_UP,
    _TOOLS,
    create_server,
)
from optivibe_optiland.session import DesignSession  # noqa: E402

# Every tool name, registered or not yet: the five inherited upstream tools, the
# thirty-one design tools including status, and five that are not registered. A
# name here that is not registered today may not appear as a whole word, in any
# case, in the instructions.
ALL_TOOL_NAMES = [
    "load_lens",
    "describe_lens",
    "check_lens",
    "first_order",
    "analyze",
    "status",
    "new_lens",
    "copy_lens",
    "lens_at_temperature",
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
    "job_status",
    "cancel_job",
    "render_layout",
    "layout_aoi",
    "record_findings",
    "answer_findings",
    "optimize",
    "ramp_aperture",
    "save_candidate",
    "promote_best",
    "find_glasses",
    "tolerance_sensitivity",
    "tolerance_monte_carlo",
    "tolerance_inverse",
    "get_viewer_lens",
    "open_viewer",
    "setup_viewer_optimizer",
    "set_zoom",
    "starting_points",
]


def _descriptions(tmp_path):
    """The registered tools' descriptions, keyed by tool name."""
    tools = asyncio.run(create_server(tmp_path).list_tools())
    return {tool.name: tool.description for tool in tools}


def test_the_closed_tool_list_is_exactly_forty_one_names():
    """The list stays closed: 41 unique names, and it covers what is registered.

    Mutation: editing the list away from these 41 (five inherited, thirty-one
    design including status, five not registered yet).
    """
    assert len(ALL_TOOL_NAMES) == 41
    assert len(set(ALL_TOOL_NAMES)) == 41
    assert set(_TOOLS) | {name for name, _ in _DESIGN_TOOLS} <= set(ALL_TOOL_NAMES)


def test_instructions_mention_only_registered_tools(tmp_path):
    """A whole-word mention of a listed tool name, in any case, must be registered.

    Mutation: write "optimize" -- or "Optimize", which a case-sensitive
    scan would let through -- into the instructions.
    """
    registered = set(_descriptions(tmp_path))
    assert registered == set(_TOOLS) | {name for name, _ in _DESIGN_TOOLS}
    text = create_server(tmp_path).instructions
    for name in ALL_TOOL_NAMES:
        mentioned = re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE)
        assert not mentioned or name in registered, name


def test_the_refusal_list_equals_the_enum(tmp_path):
    """The "the code one of ...;" clause names every Refusal value and no other.

    Mutation: drop "symlink" or "no_effect" from the clause -- a
    whole-text scan misses that because the codes recur elsewhere in the
    paragraph -- or add a code that is not a ``Refusal`` member.
    """
    text = create_server(tmp_path).instructions
    match = re.search(r"the code one of ([^;]+);", text)
    assert match is not None, "the refusal clause is missing or reworded"
    tokens = [code.strip() for code in match.group(1).split(",")]
    # the count too: a set comparison alone would let a duplicated code pass
    assert len(tokens) == len(Refusal)
    assert set(tokens) == {code.value for code in Refusal}


def test_descriptions_are_the_docstrings_and_say_no_next(tmp_path):
    """Every registered description is its session method's docstring, no more,
    bar the paragraph on server_minutes that the server adds to four tools.

    The server registers each docstring through ``inspect.cleandoc``, and the
    SDK passes ``fn.__doc__`` through unchanged when no ``description=`` is
    given (mcp/server/mcpserver/tools/base.py), so the equality holds whichever
    way the interpreter stores docstrings. Mutation: a ``description=``
    override on any tool, inherited or design, or a re-appended "Next:" line.
    """
    by_name = _descriptions(tmp_path)
    assert set(by_name) == set(_TOOLS) | {name for name, _ in _DESIGN_TOOLS}
    for name, desc in by_name.items():
        doc = getattr(DesignSession, name).__doc__
        assert doc is not None, name
        said = inspect.cleandoc(doc)
        if name in _MINUTES_NOTES:  # the server adds its clock's paragraph
            said += "\n\n" + _MINUTES_NOTES[name]
        assert desc == said, name
        assert "Next:" not in desc, name


def test_the_start_up_recipe_is_the_second_line(tmp_path):
    """Line 1 sends the agent to status; line 2 is the start-up recipe verbatim.

    Mutation: delete or reword ``_START_UP``, or move the recipe off line 2.
    """
    lines = create_server(tmp_path).instructions.splitlines()
    assert lines[0] == "Call status once at the start."
    assert lines[1] == _START_UP
    assert lines[1] == (
        "If status lists no handle, start with load_lens, new_lens or "
        "list_samples; then describe_lens."
    )


def test_the_instructions_say_what_stop_and_the_persons_edits_ask_for(tmp_path):
    """Mutation: drop any one of the three sentences."""
    text = " ".join(create_server(tmp_path).instructions.split())
    for sentence in (
        "A person watching in the GUI can press STOP; the run then ends with"
        " stop_reason cancelled.",
        "Do not restart a cancelled run unless the person asks.",
        "after Esc or STOP, or when the person says they changed the lens, call"
        " get_viewer_lens first.",
    ):
        assert sentence in text


def test_the_instructions_say_what_not_ready_means(tmp_path):
    """Mutation: drop the words."""
    text = " ".join(create_server(tmp_path).instructions.split())
    assert "not_ready means the server is not prepared yet." in text


def test_no_text_of_the_server_or_the_skill_names_a_program(tmp_path):
    """Mutation: name one client in a docstring, the instructions or the skill."""
    skills = Path(__file__).parents[2] / "skills"
    pages = {
        str(path): path.read_text(encoding="utf-8")
        for path in skills.rglob("*")
        if path.suffix in (".md", ".py")
    }
    assert pages
    texts = {
        **_descriptions(tmp_path),
        "instructions": create_server(tmp_path).instructions,
        **pages,
    }
    named = re.compile(r"(?i)claude|codex|opencode|antigravity|anthropic")
    assert {name for name, text in texts.items() if named.search(text)} == set()
