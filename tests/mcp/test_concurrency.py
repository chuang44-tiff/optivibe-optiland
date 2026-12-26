"""One re-entrant session lock, one stdout guard, one NumPy switch.

The MCP server runs each synchronous tool on its own worker thread (the SDK
hands sync tools to ``anyio.to_thread.run_sync``), so ``asyncio.gather`` over
``server.call_tool`` really does put two tools in the session at once. Each
test slows a function that runs WHILE THE LOCK IS HELD — the parent's body
(``optiland.mcp.tools.LensSession.describe_lens``) or a helper a tool body
calls (``session._material_value``, ``session._update_paraxial``,
``session._length``), never ``_exclusive`` itself — and records
``(start, end)``, the ``sys.stdout`` object and ``be.get_backend()`` seen at
BOTH ends of the locked section.

Every server-driven call goes through ``_run_bounded``: the event loop runs
on a daemon thread joined with a timeout, so a broken lock turns into a
failure that names the deadlock instead of a hung suite. The thread still
alive at that timeout is a thread stuck inside the session, and it is a
daemon, as are the anyio tool-worker threads its loop spawns (anyio creates
them without a ``daemon`` argument, so they inherit the creating thread's) —
nothing a deadlocked test leaves behind can hold up interpreter exit. With
a plain ``Lock`` where the ``RLock`` belongs, every test that drives
``set_surface`` (which re-enters the lock through ``check_lens``) meets its
own bounded failure — each of the five tests runs its full bound (20 + 10 + 30
+ 20 + 20 = 100 s < 120 s), because pytest resets
``sys.stdout`` between tests; only under ``-s``, with capture
disabled, does a leaked redirect persist to trip later tests'
guards at once — so the whole file, the re-entrancy test's 10 s join
included, still finishes, failing, inside 120 s.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import sys
import threading
import time

import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optiland.mcp import tools as upstream  # noqa: E402
from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

# A system the CookeTriplet does not already have, so the re-entrancy test's
# set_system commits instead of being refused [no_effect].
SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 5.5,
    "field_type": "angle",
    "fields": [0.0, 10.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}


def _run_bounded(coro_factory, timeout=30):
    """Run ``asyncio.run(coro_factory())`` on a daemon thread, bounded.

    A tool that deadlocks on the session lock blocks forever and hangs the
    suite, so the event loop runs on a daemon thread and the main thread
    joins with ``timeout``: a thread still alive when the join returns is a
    deadlock, and the test fails naming it. The abandoned daemon thread, and
    every anyio tool-worker thread its loop spawned, dies with the process
    rather than blocking exit. Any exception the coroutine raises is
    re-raised here, in the test's own thread, so ordinary failures report
    as usual.

    The server-driven tests pass an explicit 20-30 s bound rather than lean
    on the default: under a plain ``Lock`` four of them deadlock inside
    ``set_surface``, and their bounded failures plus the re-entrancy test's 10 s join
    must keep the whole file inside 120 s, while a correct lock — whose
    first traced call in a process also pays Optiland's numba kernel
    compile-or-cache load — leaves every test several times the seconds it
    needs.

    Args:
        coro_factory: A zero-argument callable returning the coroutine to run.
        timeout: Seconds to wait for the run before failing the test.

    Returns:
        Whatever ``asyncio.run(coro_factory())`` returned.
    """
    outcome = {}

    def target():
        try:
            outcome["result"] = asyncio.run(coro_factory())
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        pytest.fail(
            f"deadlock: the server call was still running {timeout} s after it "
            "began; a tool is holding the session lock and never released it"
        )
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def _slow_inside(monkeypatch, owner, name, delay, started=None):
    """Patch ``owner.name`` with itself, timed, noted and slowed.

    The replacement records one dict per call — ``start`` and ``end``
    (``time.perf_counter()`` around a sleep of ``delay`` seconds),
    ``stdout`` and ``backend`` (the ``sys.stdout`` object and
    ``be.get_backend()`` at the start of the section) and ``stdout_end`` and
    ``backend_end`` (the same two noted right after the sleep, before the
    original runs) — sets ``started`` (a ``threading.Event``, when given)
    before the sleep, and then runs the original and returns what it
    returns.

    Returns:
        The list the replacement appends its records to.
    """
    real = getattr(owner, name)
    records = []

    def slow(*args, **kwargs):
        record = {
            "start": time.perf_counter(),
            "stdout": sys.stdout,
            "backend": be.get_backend(),
        }
        if started is not None:
            started.set()
        time.sleep(delay)
        record["end"] = time.perf_counter()
        record["stdout_end"] = sys.stdout
        record["backend_end"] = be.get_backend()
        records.append(record)
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, slow)
    return records


def _disjoint(one, other):
    """Whether the two recorded intervals never overlap in time."""
    return one["end"] <= other["start"] or other["end"] <= one["start"]


def _assert_one_locked_block(method, where, *, allow_wraps=False):
    """Assert a method node's body is one ``with self._exclusive():`` block.

    After an optional docstring the body must be exactly ONE statement, a
    ``with`` whose single item is the call ``self._exclusive()`` — no
    validation or lens surgery may sit outside the lock, and nothing else
    may stand in for it. A decorator also runs before the body, outside
    anything the body locks, so public tools may carry none (a
    ``@_on_numpy``-style decorator would enter ``numpy_backend()`` before
    ``_exclusive()``); the closure wrapper may carry only
    ``@functools.wraps(...)``.

    Args:
        method: The ``ast`` function node to check.
        where: What to call it in the failure messages.
        allow_wraps: Whether ``@functools.wraps(...)`` is the one decorator
            allowed (True only for ``_locked_parent_method.wrapper``).
    """
    if allow_wraps:
        for decorator in method.decorator_list:
            assert (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and decorator.func.attr == "wraps"
                and isinstance(decorator.func.value, ast.Name)
                and decorator.func.value.id == "functools"
            ), (
                f"{where} carries a decorator other than "
                f"@functools.wraps(...): {ast.unparse(decorator)}; it would "
                "run outside the lock"
            )
    else:
        assert not method.decorator_list, (
            f"{where} carries {len(method.decorator_list)} decorator(s); a "
            "decorator runs before the body, outside `with "
            "self._exclusive()`, e.g. it could enter numpy_backend()"
        )
    body = list(method.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body.pop(0)  # the optional docstring
    assert len(body) == 1, (
        f"{where} has {len(body)} top-level statements: the whole body must "
        "sit inside one `with self._exclusive()` block"
    )
    (statement,) = body
    assert isinstance(statement, ast.With), (
        f"{where}'s single statement is a {type(statement).__name__}, not a "
        "`with` block"
    )
    assert len(statement.items) == 1, (
        f"{where}'s `with` must hold exactly one item, self._exclusive()"
    )
    (item,) = statement.items
    call = item.context_expr
    locked = (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "_exclusive"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "self"
        and not call.args
        and not call.keywords
    )
    assert locked, f"{where} is not guarded by `with self._exclusive():`"


def test_two_tools_are_never_in_the_session_together(tmp_path, monkeypatch):
    """One lock for every tool, inherited and design alike.

    The inherited ``describe_lens`` and the design ``set_surface`` run
    together under ``asyncio.gather``, each slowed inside the locked
    section: their intervals must not overlap, and the pair must have cost
    at least the sum of the sleeps — proof they were concurrent and the
    lock, not luck, kept them out of each other's way.
    """
    server = create_server(tmp_path)
    describe = _slow_inside(monkeypatch, upstream.LensSession, "describe_lens", 0.2)
    surface = _slow_inside(monkeypatch, session_module, "_material_value", 0.2)

    async def run():
        loaded = await server.call_tool("load_lens", {"sample": "CookeTriplet"})
        handle = loaded.structured_content["handle"]
        began = time.perf_counter()
        results = await asyncio.gather(
            server.call_tool("describe_lens", {"handle": handle}),
            server.call_tool(
                "set_surface", {"handle": handle, "index": 1, "material": "air"}
            ),
        )
        return began, results

    began, (prescription, edited) = _run_bounded(run, timeout=20)
    assert prescription.is_error is False and edited.is_error is False
    assert len(describe) == 1, "describe_lens never entered its slowed section"
    assert len(surface) == 1, "set_surface never entered its slowed section"
    assert _disjoint(describe[0], surface[0])
    assert time.perf_counter() - began >= 0.4


def test_locked_tool_may_call_another_locked_tool(tmp_path):
    """The lock is re-entrant, so tools may nest.

    ``set_system`` commits its copy and reads it back through ``check_lens``
    and ``first_order``, each of which enters ``_exclusive`` again while the
    lock is held. A plain ``Lock`` would deadlock here, so the call runs in
    a thread joined with a timeout.
    """
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    outcome = {}

    def call():
        try:
            outcome["result"] = session.set_system(handle, **SYSTEM)
        except Exception as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive(), "set_system deadlocked calling a locked tool"
    assert "result" in outcome, f"set_system raised {outcome.get('error')!r}"
    assert outcome["result"]["handle"] == handle


def test_stdout_guard_lives_inside_the_lock(tmp_path, monkeypatch):
    """Twenty concurrent calls, one redirect at a time.

    Ten ``describe_lens`` and ten ``set_surface`` calls run together under
    ``asyncio.gather`` — both tool families at once — each sleeping 20 ms
    inside the locked section and noting ``sys.stdout`` at entry and again
    after the sleep: both notes must be ``sys.stderr``, the redirect of
    that very call, for every record of both families. A guard kept outside
    the lock would let one call see another's redirect, or none, and a
    family whose tool skips the guard shows up here even while the other
    family behaves. Every call must also have succeeded — the ten edits
    give surface 1 ten distinct thicknesses so none is refused
    [no_effect] — and afterwards the original stdout must be back.
    """
    server = create_server(tmp_path)
    original_stdout = sys.stdout
    assert original_stdout is not sys.stderr, "the test would prove nothing"
    describe = _slow_inside(monkeypatch, upstream.LensSession, "describe_lens", 0.02)
    paraxial = _slow_inside(monkeypatch, session_module, "_update_paraxial", 0.02)

    async def run():
        loaded = await server.call_tool("load_lens", {"sample": "CookeTriplet"})
        handle = loaded.structured_content["handle"]
        return await asyncio.gather(
            *(
                server.call_tool("describe_lens", {"handle": handle})
                for _ in range(10)
            ),
            *(
                server.call_tool(
                    "set_surface",
                    {"handle": handle, "index": 1, "thickness": 3.0 + 0.01 * i},
                )
                for i in range(10)
            ),
        )

    # 30 s, not 20: twenty serialized calls, ten of them traced, and a cold
    # -n 8 worker pays numba's kernel compile/cache load inside this run.
    results = _run_bounded(run, timeout=30)
    assert len(results) == 20
    for i, result in enumerate(results):
        assert result.is_error is False, (
            f"call {i} refused: {result.structured_content}"
        )
    assert len(describe) == 10, "fewer describe_lens calls than expected entered"
    assert len(paraxial) == 10, "fewer set_surface calls than expected entered"
    for record in describe + paraxial:
        assert record["stdout"] is sys.stderr
        assert record["stdout_end"] is sys.stderr
        assert record["backend"] == "numpy"
    assert sys.stdout is original_stdout


def test_direct_call_waits_for_the_running_tool(tmp_path, monkeypatch):
    """The lock binds tool callers and direct callers alike.

    First half: a tool call through the server holds the lock while its
    patched helper sleeps; meanwhile another thread calls ``describe_lens``
    on the very session the server registered, not through the server. The
    direct call asks to enter while the tool is still inside (``request``
    is taken before the tool's section ends) and gets in only after it: a
    lock that lived only in ``_as_tool`` would let the two overlap.

    Second half, the mirror image: a DIRECT ``session.set_surface``
    on another thread holds the lock while its patched helper sleeps, and
    ``server.call_tool("describe_lens", ...)`` must wait for it. Here the
    direct caller is the one slowed, so a lock that skipped direct calls —
    living only in the session's tool wrappers that the server uses —
    would let the tool's ``describe_lens`` note its start before the
    direct edit's section ends. Each half patches and un-patches its own
    slowed functions in a ``monkeypatch.context()``, so the second half
    wraps the true originals, not the first half's replacements.
    """
    made = []
    real_init = DesignSession.__init__

    def tracking_init(self, root):
        real_init(self, root)
        made.append(self)

    monkeypatch.setattr(DesignSession, "__init__", tracking_init)
    server = create_server(tmp_path)
    session = made[0]
    handle = session.load_lens(sample="CookeTriplet")["handle"]

    # --- First half: a running tool keeps the direct caller out. ---
    holding = threading.Event()
    with monkeypatch.context() as mp:
        surface = _slow_inside(
            mp, session_module, "_material_value", 0.3, started=holding
        )
        describe = _slow_inside(mp, upstream.LensSession, "describe_lens", 0.05)
        request = {}

        def direct():
            request["waited"] = holding.wait(timeout=5)
            try:
                request["at"] = time.perf_counter()
                request["result"] = session.describe_lens(handle)
            except Exception as exc:
                request["error"] = exc

        thread = threading.Thread(target=direct, daemon=True)
        thread.start()
        edited = _run_bounded(
            lambda: server.call_tool(
                "set_surface", {"handle": handle, "index": 1, "material": "air"}
            ),
            timeout=20,
        )
        thread.join(timeout=10)
        assert not thread.is_alive(), "the direct call never got the lock"
        assert request.get("waited"), (
            "the direct describe_lens never saw the running tool enter its "
            "slowed section"
        )
        assert "result" in request, (
            f"the direct describe_lens raised {request.get('error')!r}"
        )
        assert edited.structured_content["handle"] == handle
        assert len(surface) == 1 and len(describe) == 1
        assert "surface_group" in request["result"]
        assert request["at"] < surface[0]["end"] <= describe[0]["start"]
        # the direct call ran inside _exclusive's stdout guard; a
        # redirect kept in the server's _as_tool instead would show up here.
        assert describe[0]["stdout"] is sys.stderr
        assert describe[0]["stdout_end"] is sys.stderr

    # --- Second half: a running direct call keeps the tool out. ---
    holding2 = threading.Event()
    with monkeypatch.context() as mp:
        length = _slow_inside(mp, session_module, "_length", 0.3, started=holding2)
        describe2 = _slow_inside(mp, upstream.LensSession, "describe_lens", 0.05)
        thickness = edited.structured_content["readback"]["surfaces"][1]["thickness"]
        direct_edit = {}

        def direct_set():
            try:
                direct_edit["result"] = session.set_surface(
                    handle, index=1, thickness=thickness + 0.5
                )
            except Exception as exc:
                direct_edit["error"] = exc

        thread2 = threading.Thread(target=direct_set, daemon=True)
        thread2.start()
        assert holding2.wait(timeout=5), (
            "the direct set_surface never entered its slowed section inside "
            "the lock"
        )
        asked = time.perf_counter()
        prescription = _run_bounded(
            lambda: server.call_tool("describe_lens", {"handle": handle}),
            timeout=20,
        )
        thread2.join(timeout=10)
        assert not thread2.is_alive(), "the direct set_surface never finished"
        assert "result" in direct_edit, (
            f"the direct set_surface raised {direct_edit.get('error')!r}"
        )
        assert prescription.is_error is False
        assert len(length) == 1 and len(describe2) == 1
        assert asked < length[0]["end"] <= describe2[0]["start"]
        # the direct edit ran inside _exclusive's stdout guard; a
        # redirect kept in the server's _as_tool instead would show up here.
        assert length[0]["stdout"] is sys.stderr
        assert length[0]["stdout_end"] is sys.stderr


def test_a_torch_caller_is_on_numpy_inside_and_torch_after(tmp_path, monkeypatch):
    """The NumPy switch belongs to the lock.

    The process runs on the torch backend while TWO ``describe_lens`` and
    TWO ``set_surface`` calls run concurrently — two of each family, so a
    ``numpy_backend()`` entered outside the lock in EITHER family contends
    with itself: the second call of that family would see, and later
    restore, the first's NumPy instead of the caller's torch, and would
    note torch inside its locked section. Every record's ``backend`` at
    entry and ``backend_end`` after the sleep must read "numpy" whichever
    family it belongs to, the four intervals must not overlap, the four
    calls must have cost at least the sum of the sleeps, and when all four
    have returned the caller's torch must be back, untouched. The two
    edits give surface 1 two distinct thicknesses so neither is refused
    [no_effect].
    """
    if "torch" not in be.list_available_backends():
        pytest.skip("PyTorch is not installed")
    server = create_server(tmp_path)
    describe = _slow_inside(monkeypatch, upstream.LensSession, "describe_lens", 0.2)
    surface = _slow_inside(monkeypatch, session_module, "_update_paraxial", 0.2)
    be.set_backend("torch")
    try:

        async def run():
            loaded = await server.call_tool("load_lens", {"sample": "CookeTriplet"})
            handle = loaded.structured_content["handle"]
            began = time.perf_counter()
            results = await asyncio.gather(
                server.call_tool("describe_lens", {"handle": handle}),
                server.call_tool("describe_lens", {"handle": handle}),
                server.call_tool(
                    "set_surface", {"handle": handle, "index": 1, "thickness": 3.31}
                ),
                server.call_tool(
                    "set_surface", {"handle": handle, "index": 1, "thickness": 3.62}
                ),
            )
            return began, results

        began, results = _run_bounded(run, timeout=20)
        assert len(results) == 4
        for i, result in enumerate(results):
            assert result.is_error is False, (
                f"call {i} refused: {result.structured_content}"
            )
        assert len(describe) == 2 and len(surface) == 2
        records = describe + surface
        for record in records:
            assert record["backend"] == "numpy"
            assert record["backend_end"] == "numpy"
        for i, one in enumerate(records):
            for other in records[i + 1 :]:
                assert _disjoint(one, other), "two tools were in the session together"
        assert time.perf_counter() - began >= 0.8
        assert be.get_backend() == "torch"
    finally:
        be.set_backend("numpy")


def test_every_public_tool_body_is_one_locked_block():
    """No tool may leave any of its work outside the lock.

    The session module's own source is parsed. Every public method of
    ``DesignSession`` must have a body that, after an optional docstring,
    is exactly ONE statement — a ``with`` whose single item is the call
    ``self._exclusive()``. A narrowed lock, as in validation or lens
    surgery left outside the block in ``set_surface``, shows up as more
    than one top-level statement; a lock replaced by something else shows
    up as a different statement or context manager, and a public method may
    carry no decorator (a decorator runs before the body, e.g. outside the
    lock). The three inherited
    tools are not class-body statements (they are built by the
    ``_locked_parent_method`` closure), so that closure's own wrapper is
    checked the same way and may carry only ``@functools.wraps``.
    ``_INHERITED`` must equal the public callables of ``LensSession`` that
    ``DesignSession`` does not define in its own class body, and each name
    in it must be set on ``DesignSession`` itself, as the closure's own
    wrapper, wrapping and closing over the right parent
    function — which is exactly what dropping their lock would look like.
    """
    tree = ast.parse(inspect.getsource(session_module))
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DesignSession"
    ]
    assert classes, "DesignSession not found in the session module's source"
    (cls,) = classes
    public = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and not node.name.startswith("_")
    ]
    assert public, "DesignSession defines no public tool methods"
    for method in public:
        _assert_one_locked_block(method, f"DesignSession.{method.name}")

    factories = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name == "_locked_parent_method"
    ]
    assert factories, (
        "_locked_parent_method not found in the session module's source: "
        "the inherited tools' lock-building closure is gone"
    )
    (factory,) = factories
    wrappers = [
        node
        for node in ast.walk(factory)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name == "wrapper"
    ]
    assert wrappers, "_locked_parent_method builds no 'wrapper' function"
    for wrapper in wrappers:
        _assert_one_locked_block(
            wrapper, "_locked_parent_method.wrapper", allow_wraps=True
        )

    # the inherited set is derived from the parent, so dropping a
    # name from _INHERITED (and letting it inherit LensSession's unlocked
    # body) fails here instead of passing silently.
    class_body_names = {
        node.name
        for node in cls.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    parent_public_names = {
        name
        for name in dir(upstream.LensSession)
        if not name.startswith("_") and callable(getattr(upstream.LensSession, name))
    }
    expected_inherited = parent_public_names - class_body_names
    assert expected_inherited == set(session_module._INHERITED), (
        f"_INHERITED is {sorted(session_module._INHERITED)} but LensSession's "
        "public callables that DesignSession does not define itself are "
        f"{sorted(expected_inherited)}: a name dropped from _INHERITED would "
        "run LensSession's unlocked body (an upstream release that adds a "
        "public tool must have it named in _INHERITED and locked "
        "deliberately)"
    )
    if not session_module._INHERITED:
        pytest.fail("the derived check needs a name to build a reference from")
    reference = session_module._locked_parent_method(session_module._INHERITED[0])
    for name in session_module._INHERITED:
        assert name in DesignSession.__dict__, (
            f"'{name}' is not set on DesignSession: it would run "
            "LensSession's unlocked body"
        )
        fn = DesignSession.__dict__[name]
        assert fn is not getattr(upstream.LensSession, name), (
            f"DesignSession.{name} is still LensSession's own function: the "
            "lock around the inherited tool was dropped"
        )
        # not just some function, but the very wrapper that
        # _locked_parent_method builds, wrapping and closing over the right
        # parent (functools.wraps copies __qualname__, so comparing that
        # would prove nothing; __code__ is shared by every call of the
        # factory and by nothing else).
        assert fn.__code__ is reference.__code__, (
            f"DesignSession.{name} is not the wrapper built by "
            "_locked_parent_method: a hand-written wrapper can skip the lock"
        )
        assert getattr(fn, "__wrapped__", None) is getattr(
            upstream.LensSession, name
        ), f"DesignSession.{name} does not wrap LensSession.{name} itself"
        free = dict(zip(fn.__code__.co_freevars, fn.__closure__ or ()))
        cell = free.get("name")
        assert cell is not None and cell.cell_contents == name, (
            f"DesignSession.{name}'s wrapper does not close over the name "
            f"'{name}': every inherited tool could be bound to one parent "
            "method"
        )
