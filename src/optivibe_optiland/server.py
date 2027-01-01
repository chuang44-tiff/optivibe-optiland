"""The design MCP server: Optiland's five tools plus the design tools.

``create_server(root)`` always registers the design tools; this server is the
design server. It is started with ``python -m optivibe_optiland --root DIR``.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import inspect
import json
import time
import typing
from collections.abc import Mapping
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, Union, get_args, get_origin

import anyio
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from optiland.optimization import CancelToken
from pydantic import BeforeValidator

from optivibe_optiland._compat import did_you_mean
from optivibe_optiland.refusals import Refusal, refuse
from optivibe_optiland.session import CALL_TOKEN, DesignSession

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mcp.server.context import (
        CallNext,
        HandlerResult,
        ServerMiddleware,
        ServerRequestContext,
    )

_TOOLS = ("load_lens", "describe_lens", "check_lens", "first_order", "analyze")
# Read only: no file is written and the network is not reached; lenses live in
# the session.
_ANNOTATIONS = ToolAnnotations(read_only_hint=True, open_world_hint=False)
# These change a lens in the session.
_EDIT = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=False,
)
# save_lens can overwrite a file when overwrite=True.
_WRITE = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=False,
    open_world_hint=False,
)
# status only reports what the session already knows.
_STATUS = ToolAnnotations(
    read_only_hint=True,
    idempotent_hint=True,
    open_world_hint=False,
)
# render_layout writes nothing and changes no lens: the picture goes to the
# agent as the MCP image it returns, and the same lens and options always give
# the same picture.
_LAYOUT = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
# optimize replaces the lens in the session with the design it accepted, and
# writes a changed lens to trail/; re-running it is not the same run twice.
_OPTIMIZE = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=False,
    open_world_hint=False,
)
# The candidate store: both tools write under the root, and each
# replaces something that was there before — a keeper, or a manifest.
_CANDIDATE = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=False,
    open_world_hint=False,
)
# starting_points adds lenses to the session, not the same ones for every seed,
# and its first use downloads model files.
_GENERATE = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=True,
)
# The clock behind server_minutes: the minutes since create_server.
_clock = time.monotonic
_MINUTES_NOTE = (
    "The answer also has server_minutes, the minutes since the server started "
    "(see status)."
)
# The tools whose answers carry server_minutes, each with the last paragraph of
# its description.
_MINUTES_NOTES = {
    "status": (
        "Through this server the answer also has server_minutes, the minutes since "
        "the server started. Note it when a task begins: the difference is the time "
        "you have used."
    ),
    "optimize": _MINUTES_NOTE,
    "ramp_aperture": _MINUTES_NOTE,
    "grade": _MINUTES_NOTE,
}
# The start-up recipe the agent reads right after the status line.
_START_UP = (
    "If status lists no handle, start with load_lens, new_lens or list_samples; "
    "then describe_lens."
)
# The glass finder's sentence of the instructions, held whole on a single line.
_GLASSES_NOTE = (
    "find_glasses looks a glass up by name, searches by nd/vd range, or ranks "
    "achromat partners for partner_of by |delta_pgf|/|delta_vd|; a value the "
    "catalog lacks is null (never 0), and nd, vd, pgf and dpgf each carry "
    "their provenance."
)
_DESIGN_INSTRUCTIONS = f"""\
Call status once at the start.
{_START_UP}
OptiVibe for Optiland, unofficial: build, check and save lenses with tool calls.

Handles: load_lens, new_lens, copy_lens, lens_at_temperature and
get_viewer_lens return a handle such as "lens-1"; starting_points returns
several.
Every other tool takes a handle. A lens lives in this session only; use
save_lens to keep it. Work on copy_lens variants and keep the original.

Candidates: save_candidate keeps a numbered copy of a lens with its
verify_lens and grade verdicts; promote_best copies a passing candidate to
BEST_<name>.json, or a failing one only with force and a reason.

lens_at_temperature returns a new handle for the lens at another temperature
(Optiland's thermal model); measure it with the usual tools.

Zoom: set_zoom gives a lens 2 to 8 positions that differ in some air gaps, and
describe_lens shows the table; first_order, evaluate, grade, verify_lens and
render_layout take a position, save_lens writes a zoom as a .json file that
load_lens reads back as a zoom, and a tool that does not work on a zoom yet
refuses it. optimize works on all positions at once; floors work on a zoom,
except min_edge_air, and a person watching sees position 0 only.
insert_surface, remove_surface and scale_lens change every position; a surface
whose gap moves is not removed.

Starting points: starting_points generates lenses from f-number, half field and
focal length, and stores each under its own handle. It needs the optional design
extra, usually takes 10 to 60 s and cannot be stopped by STOP or Esc. The one
exception to "Files" below: its first use downloads model files from the network
into the user's cache.

Glasses: {_GLASSES_NOTE}

Numbers: every design tool computes on the NumPy backend, whatever backend the
server process uses, and puts the backend back afterwards. Lengths are mm,
wavelengths um, angles deg. A result you can trust is one read back from the
lens: mutating tools return "readback", the values re-read from the lens.

Refusals: a design tool that refuses raises an error whose message reads
"[code] problem. Fix: remedy", the code one of unknown_handle, unknown_name,
unknown_material, bad_input, out_of_range, optic_refused, no_stop,
unsupported_system, metric_refused, no_effect, stop_unset, stop_remove,
outside_root, bad_file_type, not_found, symlink, is_directory, exists,
write_failed, render_failed, ambiguous_name, missing_data, no_viewer,
viewer_no_answer, viewer_busy, viewer_failed, viewer_edited, cancelled,
not_installed, no_design, not_ready; the
fix says what to do next. The five viewer_ and no_viewer codes are about the
window: none open, an old or frozen one, one that is busy, one that could not be
opened or whose lens could not be taken or set up, or one the person has edited.
not_ready means the server is not prepared yet. No client ever sees
cancelled: a cancelled call is not answered. Branch on the code, not on the
sentence, and do the fix. The five inherited upstream tools
(load_lens, describe_lens, check_lens, first_order, analyze) keep Optiland's
own text: they may refuse with plain text and no [code], and only their
unknown handle, unknown sample, unknown argument and zoom refusals are coded.
A refused call leaves the lens unchanged, and so does a call that reports "restored".
no_effect means the call asked for what the lens already has.

Stop: a lens may have no stop while you build it, but first order, analyses
and checks need one. Never freeze the stop, and do not put it on surface 1:
is_stop=True moves the stop, unset it is refused [stop_unset], removing the
stop surface is refused [stop_remove], and an edit that leaves the stop on
surface 1 succeeds with a warning naming the rule.

Aspheres: set_asphere gives a surface even aspheric terms (r^4 and up), or
removes them; use aspheres only when the brief allows them.

Assessment: verify_lens gives the system check (verdict pass, fail or refused;
a row that could not be judged is not_evaluated, which is not a fail), evaluate
gives one row per metric and field with its value, unit, basis and reason, and
grade grades the lens against a .json criteria file under --root (rows carry
the criterion id, the value, the threshold and a verdict of pass, fail, refused
or not_graded). All three read the lens and never change it, all three refuse a
lens with no stop, and a metric they cannot stand behind is a null value with
its reason, never a zero. The object is at infinity or at a finite distance,
which a criteria file gives as object_distance_mm and object_distance_rel_tol.
An air space between elements
whose on-axis or edge thickness is 0 or less (the elements touch or cross)
fails verify.

Optimization: optimize runs Optiland's own damped least squares inside a time
budget, keeps the result under the handle only when the merit is no worse and
the lens still verifies, and holds glass and air thicknesses above floors by
default (floors=null drops them). A run that is not kept leaves the lens as it
was. Call optimize with dry_run=True to check the merit and the variables
before a long run. ramp_aperture steps the aperture to a target, optimizing at
each step, and keeps the last step that verified. A person watching in the GUI
can press STOP; the run then ends with stop_reason cancelled. Do not restart a
cancelled run unless the person asks.

Tolerancing: tolerance_sensitivity sweeps each tolerance to its two limits and
tolerance_monte_carlo draws them all at once from a seed; tolerance_inverse
finds the largest limit each may have on its own. All three read the lens, run
on a copy, change nothing, and can be stopped by a person watching in the GUI
(stop_reason cancelled).

Cancelling: Esc in the client or STOP in the window ends the run, and the lens
keeps what a stopped run keeps. After STOP the tool returns its result; after
Esc the client never sees it.

The person's edits: after Esc or STOP, or when the person says they changed the
lens, call get_viewer_lens first. With source "edited" go on with the new
handle; with "unchanged" or [no_viewer], call describe_lens on your own handle:
it shows the lens the stopped run kept. While kept_left is above 0, tell the
person and ask which version they want. When the person asks to see the lens or
the window, call open_viewer; a design needs no window.

The optimizer by hand: when the person asks to have it prepared so that they
run it themselves, call setup_viewer_optimizer; it runs nothing.

Pictures: render_layout draws the lens with labelled surfaces and returns a
JSON summary and the picture; read numbers from describe_lens, not from the
picture. A picture stays in the conversation and costs context: use a
smaller max_size for a quick look.

Files: lenses and criteria are read and written only under the server's --root.
save_lens writes .json (Optiland), .zmx (Zemax), .seq (CODE V) and .len (OSLO)
files and refuses to overwrite unless overwrite=True;
grade reads a .json criteria file and grades against it.
"""
_DESIGN_TOOLS = (
    ("status", _STATUS),
    ("new_lens", _EDIT),
    ("copy_lens", _EDIT),
    ("list_samples", _ANNOTATIONS),
    ("set_system", _EDIT),
    ("save_lens", _WRITE),
    ("insert_surface", _EDIT),
    ("remove_surface", _EDIT),
    ("set_surface", _EDIT),
    ("set_asphere", _EDIT),
    ("image_solve", _EDIT),
    ("scale_lens", _EDIT),
    ("build_lens", _EDIT),
    # The three assessment tools read the lens and its criteria file; they
    # change nothing in the session or on disk.
    ("verify_lens", _ANNOTATIONS),
    ("evaluate", _ANNOTATIONS),
    ("grade", _ANNOTATIONS),
    # The layout picture; it is registered through an adapter
    # (see _layout_tool), not straight off the session.
    ("render_layout", _LAYOUT),
    # The design optimizer: it replaces the lens in the session
    # when the run is kept.
    ("optimize", _OPTIMIZE),
    # The aperture ramp: it replaces the lens with the design of
    # the last step that verified, and so stands or falls with optimize.
    ("ramp_aperture", _OPTIMIZE),
    # The candidate store: both tools write under the root and
    # replace a keeper or a manifest, and neither is the same call twice.
    ("save_candidate", _CANDIDATE),
    ("promote_best", _CANDIDATE),
    # The glass finder: a pure read of Optiland's own
    # GlassTable, read-only and closed-world like the other read tools.
    ("find_glasses", _ANNOTATIONS),
    # The tolerancing tools: thin wrappers of Optiland's own
    # tolerancing, run on a copy of the lens; they change nothing.
    ("tolerance_sensitivity", _ANNOTATIONS),
    ("tolerance_monte_carlo", _ANNOTATIONS),
    ("tolerance_inverse", _ANNOTATIONS),
    # Like copy_lens it adds a lens under a new handle and changes no lens.
    ("lens_at_temperature", _EDIT),
    # The person's lens from the watch window, under a new handle.
    ("get_viewer_lens", _EDIT),
    # It starts the window, no lens changes.
    ("open_viewer", _EDIT),
    # It changes what the window shows, no lens.
    ("setup_viewer_optimizer", _EDIT),
    # Positions of a zoom lens: a table of gaps beside the lens in the session.
    ("set_zoom", _EDIT),
    # Generated starting lenses, each under a new handle.
    ("starting_points", _GENERATE),
)


# Containers without item types: anything may be in them, as in Any.
_BARE_CONTAINERS = (dict, list, tuple, typing.Dict, typing.List, typing.Tuple)  # noqa: UP006


def _leaf_types(annotation: Any) -> set[Any]:
    """The types an annotation is made of, as far as a value can be converted.

    Args:
        annotation: An evaluated parameter annotation.

    Returns:
        The members of a union, the items of a list or tuple, the values (not
        the keys) of a dict and the type inside ``Annotated``, at any depth;
        anything else, ``Literal`` included, as it stands. ``dict``, ``list``,
        ``tuple`` and their ``typing`` names without item types count as ``Any``.
    """
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Annotated:
        return _leaf_types(args[0])
    if annotation in _BARE_CONTAINERS:
        return {Any}
    if origin is dict:
        return _leaf_types(args[1])
    if origin in (Union, UnionType, list, tuple):
        return set().union(*map(_leaf_types, args))
    return {annotation}


def _takes_bare_number(annotation: Any) -> bool:
    """Whether a number on its own, outside any list or dict, fits the argument."""
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Annotated:
        return _takes_bare_number(args[0])
    if origin in (Union, UnionType):
        return any(map(_takes_bare_number, args))
    return annotation in (int, float)


def _holds_bool(value: Any) -> bool:
    """Whether a bool is the value or sits in its lists, tuples or dict values."""
    # A loop: this check does not recurse on deep nesting (json.dumps may).
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, bool):
            return True
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
    return False


def _number_guard(name: str, bare: bool) -> Callable[[Any], Any]:
    """Build the check that keeps true and false out of a number argument.

    The SDK converts them to 1 and 0 before the tool runs, so the check has to
    see the value before that conversion.

    Args:
        name: The argument the refusal names.
        bare: Whether the argument takes a number on its own.

    Returns:
        A validator that returns the value untouched, or raises the
        ``[bad_input]`` refusal when there is a bool anywhere in it.
    """

    def guard(value: Any) -> Any:
        if not _holds_bool(value):
            return value
        text = json.dumps(value, default=str)
        if bare and isinstance(value, bool):
            raise refuse(Refusal.BAD_INPUT, f"{name} must be a number, got {text}")
        if len(text) > 80:
            text = text[:77] + "..."
        raise refuse(
            Refusal.BAD_INPUT, f"{name} takes numbers, not true or false, got {text}"
        )

    return guard


def _guarded_signature(tool: Callable[..., Any]) -> inspect.Signature:
    """The tool's signature with a guard on every argument that takes numbers.

    An argument that also takes a bool or ``Any`` stays as it is. The guard
    changes no schema.

    Args:
        tool: A session method or an adapter with its own ``__signature__``.

    Returns:
        The signature to register, its return annotation kept as it was.
    """
    signature = inspect.signature(tool, eval_str=True)
    parameters = []
    for parameter in signature.parameters.values():
        types = _leaf_types(parameter.annotation)
        if types & {int, float} and not types & {bool, Any}:
            bare = _takes_bare_number(parameter.annotation)
            guard = BeforeValidator(_number_guard(parameter.name, bare))
            parameter = parameter.replace(
                annotation=Annotated[parameter.annotation, guard]
            )
        parameters.append(parameter)
    return signature.replace(parameters=parameters)


def _as_tool(tool: Callable[..., Any]) -> Callable[..., Any]:
    """Adapt a session method to run as an MCP tool.

    Re-implemented here; the same wrapper lives in the upstream
    ``optiland/mcp/server.py`` (not imported: its name is private). Unlike
    upstream's, the wrapper also carries the guarded signature, and its
    docstring is without the indentation that Python below 3.13 keeps.
    """

    @functools.wraps(tool)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        # stdout carries the protocol; the session redirects anything a tool
        # prints there to stderr, under its own lock.
        try:
            return tool(*args, **kwargs)
        except ValueError as exc:
            # A ValueError, which Optiland raises for bad input, becomes a
            # ToolError so that the client sees its message; the SDK hides the
            # text of any other exception.
            raise ToolError(str(exc)) from exc

    if wrapper.__doc__:
        wrapper.__doc__ = inspect.cleandoc(wrapper.__doc__)
    # The SDK builds its argument model from this, not from the method.
    wrapper.__signature__ = _guarded_signature(tool)
    return wrapper


def _timed(tool: Callable[..., Any], started: float) -> Callable[..., Any]:
    """Add ``server_minutes`` to what a session method answers.

    The model has no clock of its own. A refusal raises and so carries none,
    and the session's own answer stays as it is.

    Args:
        tool: A session method that returns a dict.
        started: The reading of the clock when the server was made.

    Returns:
        The method with the minutes since ``started``, to one decimal, in its
        answer.
    """

    @functools.wraps(tool)
    def timed(*args: Any, **kwargs: Any) -> Any:
        result = tool(*args, **kwargs)
        return {**result, "server_minutes": round((_clock() - started) / 60, 1)}

    return timed


def _layout_tool(session: DesignSession) -> Callable[..., Any]:
    """Build the MCP adapter for ``session.render_layout``.

    The session method answers with the plain ``(summary, png)`` pair; the
    tool answers with the summary as text and the picture as one image.
    ``functools.wraps`` carries the session docstring over, so the MCP
    description is the docstring. ``__signature__`` is the session method's
    signature with the return annotation removed: kept, the inherited
    ``-> tuple[dict, bytes]`` makes the MCP SDK's ``MCPServer`` derive an
    output schema from it and fail every call; removed, the result is
    ``[text, image]`` with no schema.

    Args:
        session: The session whose ``render_layout`` the tool calls.

    Returns:
        The adapter function, ready for :func:`_as_tool`.
    """
    method = session.render_layout

    @functools.wraps(method)
    def render_layout(*args: Any, **kwargs: Any) -> Any:
        summary, png = method(*args, **kwargs)
        return [summary, Image(data=png, format="png")]

    # eval_str: the session module defers its annotations, and the SDK reads
    # a set __signature__ without evaluating the strings itself.
    signature = inspect.signature(method, eval_str=True)
    render_layout.__signature__ = signature.replace(
        return_annotation=inspect.Signature.empty
    )
    return render_layout


async def _cancel_with_call(
    ctx: ServerRequestContext[Any, Any], call_next: CallNext
) -> HandlerResult:
    """Middleware: give each tool call a token that ends when the call does early.

    The SDK cancels a request's scope when the client sends
    ``notifications/cancelled`` or goes away, but a tool runs in a worker
    thread that the scope waits for. A task beside the call feels the
    cancellation at once and cancels the call's token, which the run polls.

    Args:
        ctx: The inbound message.
        call_next: The rest of the middleware chain and the handler.

    Returns:
        What the handler returned.
    """
    if ctx.method != "tools/call":
        return await call_next(ctx)
    token = CancelToken()
    finished = False

    async def watch(*, task_status: anyio.abc.TaskStatus[None]) -> None:
        try:
            task_status.started()
            await anyio.sleep_forever()
        finally:
            if not finished:
                token.cancel()

    result: HandlerResult = None
    failure: Exception | None = None
    reset = CALL_TOKEN.set(token)
    try:
        async with anyio.create_task_group() as tasks:
            await tasks.start(watch)
            try:
                result = await call_next(ctx)
            except Exception as exc:
                # Raised after the group, which would wrap it in an
                # ExceptionGroup and lose the error the client is owed.
                failure = exc
            finished = True
            tasks.cancel_scope.cancel()
    finally:
        CALL_TOKEN.reset(reset)
    if failure is not None:
        raise failure
    return result


def _quoted(name: str) -> str:
    """A name the client sent, cut to 40 characters and quoted."""
    return repr(name if len(name) <= 40 else name[:37] + "...")


def _unknown_argument_text(tool: str, unknown: list[str], takes: list[str]) -> str:
    """The refusal of a call that sends names the tool does not have.

    Args:
        tool: The name of the tool called.
        unknown: The names it does not have, in the order sent.
        takes: The names it has.

    Returns:
        The ``[bad_input]`` text, naming at most 5 of ``unknown`` and a close
        match for the first of those that has one.
    """
    shown = unknown[:5]
    noun = "argument" if len(unknown) == 1 else "arguments"
    names = ", ".join(map(_quoted, shown))
    if len(unknown) > len(shown):
        names += f" and {len(unknown) - len(shown)} more"
    suggestion = next(filter(None, (did_you_mean(n, takes) for n in shown)), "")
    listed = ", ".join(takes) or "no arguments"
    message = f"{tool} has no {noun} {names}.{suggestion} It takes {listed}."
    fix = None if takes else "call again with no arguments"
    return str(refuse(Refusal.BAD_INPUT, message, fix=fix))


def _refuse_unknown_arguments(server: MCPServer) -> ServerMiddleware[Any]:
    """Build the middleware that refuses an argument name a tool does not have.

    The SDK drops such a name and runs the tool with its defaults, so a
    misspelled argument would pass unnoticed.

    Args:
        server: The server whose published tools give the names.

    Returns:
        The middleware.
    """
    takes: dict[str, list[str]] | None = None

    async def refuse_unknown(
        ctx: ServerRequestContext[Any, Any], call_next: CallNext
    ) -> HandlerResult:
        nonlocal takes
        params = ctx.params
        if (
            ctx.request_id is None
            or ctx.method != "tools/call"
            or not isinstance(params, Mapping)
        ):
            return await call_next(ctx)
        name, arguments = params.get("name"), params.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, Mapping):
            return await call_next(ctx)
        if takes is None:
            takes = {
                tool.name: list(tool.input_schema.get("properties", {}))
                for tool in await server.list_tools()
            }
        if name not in takes:
            return await call_next(ctx)
        unknown = [key for key in arguments if key not in takes[name]]
        if not unknown:
            return await call_next(ctx)
        text = _unknown_argument_text(name, unknown, takes[name])
        # The words the SDK puts before every other refusal of a tool.
        content = TextContent(type="text", text=f"Error executing tool {name}: {text}")
        return CallToolResult(content=[content], is_error=True)

    return refuse_unknown


def create_server(root: str | Path) -> MCPServer:
    """Build the design MCP server.

    Args:
        root: The only directory, including its subdirectories, that lens
            files may be loaded from and saved to.

    Returns:
        A server with the Optiland and design tools registered, not yet
        running.
    """
    session = DesignSession(root)
    started = _clock()

    @contextlib.asynccontextmanager
    async def looking(_: MCPServer) -> AsyncIterator[dict[str, Any]]:
        """Look for a watch window while the server serves."""
        session._watch.follow()
        try:
            yield {}
        finally:
            session._watch.unfollow()

    # The watch link's threads belong to this process, not to the viewer:
    # when the server goes, the link goes with it. What is
    # registered is the session's unlocked exit path, not ``close``: a tool
    # still running in a daemon thread must not decide when the process is
    # allowed to leave.
    atexit.register(session._shutdown_watch)
    server = MCPServer(
        "optivibe-optiland", instructions=_DESIGN_INSTRUCTIONS, lifespan=looking
    )
    # Before the cancel middleware, so that a refused call starts no task.
    server.middleware.append(_refuse_unknown_arguments(server))
    server.middleware.append(_cancel_with_call)
    for name in _TOOLS:
        server.add_tool(_as_tool(getattr(session, name)), annotations=_ANNOTATIONS)
    for name, note in _DESIGN_TOOLS:
        tool = (
            _layout_tool(session) if name == "render_layout" else getattr(session, name)
        )
        if name in _MINUTES_NOTES:
            tool = _as_tool(_timed(tool, started))
            # its own paragraph, behind the cleaned docstring
            tool.__doc__ += "\n\n" + _MINUTES_NOTES[name]
        else:
            tool = _as_tool(tool)
        server.add_tool(tool, annotations=note)
    return server
