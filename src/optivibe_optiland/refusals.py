"""Refusal codes shared by the design tools.

Every ``ValueError`` a design tool raises reads ``[code] problem. Fix:
remedy``, so a client can branch on the code and not on the sentence and the
agent is told what to do next. :data:`FIX` holds the default remedy of each
code; a call site whose situation needs other advice passes its own ``fix``.
"""

from __future__ import annotations

from enum import StrEnum


class Refusal(StrEnum):
    """Why a design tool refused a request."""

    UNKNOWN_HANDLE = "unknown_handle"
    UNKNOWN_NAME = "unknown_name"
    UNKNOWN_MATERIAL = "unknown_material"
    BAD_INPUT = "bad_input"
    OUT_OF_RANGE = "out_of_range"
    OPTIC_REFUSED = "optic_refused"
    # The three the assessment tools add: a lens nothing can be traced through,
    # a system the design helpers cannot read, and a row left without a value
    # because the measurement refused it (only ever a row's ``code``, never
    # raised).
    NO_STOP = "no_stop"
    UNSUPPORTED_SYSTEM = "unsupported_system"
    METRIC_REFUSED = "metric_refused"
    NO_EFFECT = "no_effect"
    STOP_UNSET = "stop_unset"
    STOP_REMOVE = "stop_remove"
    OUTSIDE_ROOT = "outside_root"
    BAD_FILE_TYPE = "bad_file_type"
    NOT_FOUND = "not_found"
    SYMLINK = "symlink"
    IS_DIRECTORY = "is_directory"
    EXISTS = "exists"
    WRITE_FAILED = "write_failed"
    # The layout picture: the draw raised inside the picture function;
    # no PNG is left on disk and the reason is carried in the message.
    RENDER_FAILED = "render_failed"
    # The glass finder: a bare partner_of name that stands in two or
    # more catalogs, and a reference glass whose own row lacks the vd or pgf
    # the partner ranking needs.
    AMBIGUOUS_NAME = "ambiguous_name"
    MISSING_DATA = "missing_data"
    # get_viewer_lens: no window to ask, no reply in time, a window that
    # cannot answer just now, and an answer that could not be used.
    NO_VIEWER = "no_viewer"
    VIEWER_NO_ANSWER = "viewer_no_answer"
    VIEWER_BUSY = "viewer_busy"
    VIEWER_FAILED = "viewer_failed"
    # setup_viewer_optimizer: the person has changed the lens there.
    VIEWER_EDITED = "viewer_edited"
    # The client cancelled the call while it waited for the session.
    CANCELLED = "cancelled"
    # starting_points: a package it needs cannot be imported, and a request
    # the generator found no lens for.
    NOT_INSTALLED = "not_installed"
    NO_DESIGN = "no_design"
    # launch.py: the server's environment could not be prepared or started.
    NOT_READY = "not_ready"


# The default remedy of every refusal code: one short sentence telling the
# agent what to do next, true at EVERY call site of that code, so it is
# context-neutral. A call site that needs the specific advice its own message
# gives passes ``fix=`` to :func:`refuse` instead.
FIX: dict[Refusal, str] = {
    Refusal.UNKNOWN_HANDLE: "pass one of the known handles the message lists, or "
    "call load_lens or new_lens to make one",
    Refusal.UNKNOWN_NAME: "pick one of the names the message lists",
    Refusal.UNKNOWN_MATERIAL: "give a glass name the material database knows, "
    'such as "N-BK7", or the pair [name, catalog]',
    Refusal.BAD_INPUT: "correct the named argument and call again",
    Refusal.OUT_OF_RANGE: "give a value that meets the bound the message names",
    Refusal.OPTIC_REFUSED: "check the lens with verify_lens and fix what it names",
    Refusal.NO_STOP: "set the stop with insert_surface or set_surface (is_stop=True)",
    Refusal.UNSUPPORTED_SYSTEM: "update the lens with set_system or its surfaces "
    "so it has what the message names",
    Refusal.METRIC_REFUSED: "fix the lens property the row's why names",
    Refusal.NO_EFFECT: "omit the call",
    Refusal.STOP_UNSET: "move the stop with is_stop=True instead of unsetting it",
    Refusal.STOP_REMOVE: "move the stop first with set_surface(index, "
    "is_stop=True) on another surface",
    Refusal.OUTSIDE_ROOT: "pass a path inside the server's root directory",
    Refusal.BAD_FILE_TYPE: "use a file name with the suffix the message "
    "names, under the root",
    Refusal.NOT_FOUND: "pass the path of something that exists under the root",
    Refusal.SYMLINK: "save to a plain file path, not a symbolic link",
    Refusal.IS_DIRECTORY: "pass the path of a file, not a directory",
    Refusal.EXISTS: "pass overwrite=True to replace it, or save under a new name",
    Refusal.WRITE_FAILED: "choose another path under the root that the server "
    "can write",
    Refusal.RENDER_FAILED: "fix the lens problem the reason names, then call again",
    Refusal.AMBIGUOUS_NAME: "pass the pair [name, catalog] to say which glass",
    Refusal.MISSING_DATA: "pick a reference glass whose catalog has the value "
    "the message names",
    Refusal.NO_VIEWER: "call open_viewer if the person wants the window, or go on "
    "with your own handle",
    Refusal.VIEWER_NO_ANSWER: "ask the person to restart the viewer, then call again",
    Refusal.VIEWER_BUSY: "ask the person to close the dialog or wait for the "
    "window's optimization, then call again",
    Refusal.VIEWER_EDITED: "call get_viewer_lens, then set the optimizer up on "
    "that handle",
    Refusal.VIEWER_FAILED: "tell the person the window's lens could not be taken, "
    "and why",
    Refusal.CANCELLED: "call again if it is still wanted",
    Refusal.NOT_INSTALLED: "install the optional package or extra the message "
    "names in the server's environment and restart the server",
    Refusal.NO_DESIGN: "relax the constraint the message names, allow more "
    "elements, take a slower f/#, or another seed",
    Refusal.NOT_READY: "ask the person to check the internet connection and the "
    "free disk space, then call again",
}


def refuse(code: Refusal, message: str, *, fix: str | None = None) -> ValueError:
    """Build the ValueError a tool raises: ``[code] message. Fix: fix``.

    Args:
        code: The refusal code.
        message: What was wrong. It keeps its own ending: a period joins it to
            the fix only when it does not already end in ``.``, ``?`` or ``!``.
        fix: The remedy to carry out. ``None`` takes the default of ``code``
            from :data:`FIX`; a call site whose situation needs its own advice
            passes it here, and then the message keeps only the problem, so no
            remedy is said twice.

    Returns:
        The exception, ready to ``raise``.

    Raises:
        TypeError: When ``fix`` is given but empty or only whitespace: a
            missing remedy is a programming error, not a refusal.
    """
    if fix is not None and not fix.strip():
        raise TypeError(f"refuse() needs a real fix, not {fix!r}.")
    remedy = FIX[code] if fix is None else fix
    sep = "" if message.endswith((".", "?", "!")) else "."
    return ValueError(f"[{code.value}] {message}{sep} Fix: {remedy}")
