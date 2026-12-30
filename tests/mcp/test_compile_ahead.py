"""``compile_ahead``: the process that compiles Optiland's ray tracing ahead.

Nothing is compiled and no such process is started here: ``Popen`` is a recorder,
the traces are replaced, and the folder of the package ``optiland``, where the
note goes, is a temporary one.
"""

from __future__ import annotations

import logging
import os
import platform
import runpy
import subprocess
import sys
import threading
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

import optiland
from optiland.geometries import EvenAsphere
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture, UnclippedAperture

from optivibe_optiland import __main__, compile_ahead

pytestmark = pytest.mark.usefixtures("numpy_entry")

TIMEOUT = 5.0
COMMAND = [sys.executable, "-P", "-m", "optivibe_optiland.compile_ahead"]
# Set by the test, so that each platform can be tried on any.
WINDOWS = {
    "CREATE_NO_WINDOW": 0x08000000,
    "CREATE_NEW_PROCESS_GROUP": 0x00000200,
    "IDLE_PRIORITY_CLASS": 0x00000040,
}


@pytest.fixture
def note(tmp_path, monkeypatch):
    """Where the note goes: into a temporary folder of the package ``optiland``."""
    package = tmp_path / "optiland"
    package.mkdir()
    monkeypatch.setattr(optiland, "__file__", str(package / "__init__.py"))
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    return package / "__pycache__" / "optivibe-compiled.txt"


def line(cache=""):
    versions = {
        name: metadata.version(name)
        for name in ("optivibe-optiland", "optiland", "numba")
    }
    return (
        ", ".join(f"{name} {version}" for name, version in versions.items())
        + f", Python {platform.python_version()}, {platform.machine()}, cache {ascii(cache)}"
    )


def put(note, first, state, age=0.0):
    note.parent.mkdir(exist_ok=True)
    note.write_text(f"{first}\n{state}\n", encoding="utf-8")
    then = time.time() - age
    os.utime(note, (then, then))


def lines(note):
    return note.read_text(encoding="utf-8").splitlines() if note.exists() else None


class Popen:
    """Notes each start.

    Its ``wait`` stays until the test lets it end, and ends by itself after
    ``TIMEOUT``.
    """

    def __init__(self, note):
        self.note = note
        self.calls = []
        self.found = []
        self.waiter = None
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, command, **options):
        self.calls.append((command, options))
        self.found.append(lines(self.note))
        return self

    def wait(self):
        self.waiter = threading.current_thread()
        self.entered.set()
        self.release.wait(TIMEOUT)
        return 0


@pytest.fixture
def popen(note, monkeypatch):
    recorder = Popen(note)
    monkeypatch.setattr(subprocess, "Popen", recorder)
    yield recorder
    recorder.release.set()


def fail(error):
    def failing(*args, **kwargs):
        raise error

    return failing


@pytest.mark.parametrize("system", ["win32", "linux", "darwin"])
def test_without_a_note_one_process_is_started(note, popen, monkeypatch, system):
    expected = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "cwd": sys.prefix,
    }
    if system == "win32":
        for name, value in WINDOWS.items():
            monkeypatch.setattr(subprocess, name, value, raising=False)
        expected["creationflags"] = 0x08000240
    else:
        expected["start_new_session"] = True
    first = line()
    monkeypatch.setattr(sys, "platform", system)

    compile_ahead.start()

    assert popen.calls == [(COMMAND, expected)]
    assert popen.found == [[first, "started"]]
    assert lines(note) == [first, "started"]
    assert popen.entered.wait(TIMEOUT)
    assert popen.waiter is not threading.current_thread()
    assert popen.waiter.daemon
    assert popen.waiter.is_alive()  # ``start`` did not wait for it


def done(note):
    put(note, line(), "done")


def done_long_ago(note):
    put(note, line(), "done", age=100_000)


def just_started(note):
    put(note, line(), "started")


def started_a_while_ago(note):
    put(note, line(), "started", age=590)


def a_little_in_the_future(note):
    put(note, line(), "started", age=-30)


def a_third_line(note):
    put(note, line(), "done\nmore")


def started_long_ago(note):
    put(note, line(), "started", age=601)


def from_the_future(note):
    put(note, line(), "started", age=-3600)


def another_optiland(note):
    ours = f", optiland {metadata.version('optiland')},"
    assert ours in line()
    put(note, line().replace(ours, ", optiland 0.0.0,"), "done")


def another_cache(note):
    put(note, line(cache="elsewhere"), "done")


def empty(note):
    put(note, "", "")
    note.write_bytes(b"")


def no_utf_8(note):
    note.parent.mkdir()
    note.write_bytes(b"\xff\xfe\x00")


def a_folder(note):
    note.mkdir(parents=True)


@pytest.mark.parametrize(
    ("there", "started"),
    [
        (done, 0),
        (done_long_ago, 0),
        (just_started, 0),
        (started_a_while_ago, 0),
        (a_little_in_the_future, 0),
        (a_third_line, 1),
        (started_long_ago, 1),
        (from_the_future, 1),
        (another_optiland, 1),
        (another_cache, 1),
        (empty, 1),
        (no_utf_8, 1),
        (a_folder, 0),
    ],
)
def test_what_a_note_starts(note, popen, there, started):
    there(note)

    compile_ahead.start()

    assert len(popen.calls) == started
    if there is a_folder:
        assert list(note.parent.iterdir()) == [note]


def test_the_cache_folder_is_part_of_the_note(note, popen, monkeypatch):
    monkeypatch.setenv("NUMBA_CACHE_DIR", "one")
    put(note, line(cache="one"), "done")
    compile_ahead.start()
    assert popen.calls == []

    monkeypatch.setenv("NUMBA_CACHE_DIR", "two")
    compile_ahead.start()
    assert len(popen.calls) == 1
    assert lines(note) == [line(cache="two"), "started"]


def test_a_note_that_cannot_be_read_counts_as_none(note, popen, monkeypatch):
    done(note)
    read = Path.read_text

    def refused(path, *args, **kwargs):
        if path == note:
            raise PermissionError(path)
        return read(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", refused)
        compile_ahead.start()

    assert len(popen.calls) == 1


def test_a_note_that_cannot_be_replaced_starts_nothing(note, popen, monkeypatch):
    monkeypatch.setattr(os, "replace", fail(OSError("read only")))

    compile_ahead.start()

    assert popen.calls == []
    assert list(note.parent.iterdir()) == []


def test_the_note_is_replaced_by_a_file_of_this_process(note, popen, monkeypatch):
    put(note, "another", "done")
    before = note.read_bytes()
    given = []

    def refused(source, target):
        given.append((Path(source), Path(target)))
        raise OSError("in use")

    monkeypatch.setattr(os, "replace", refused)

    compile_ahead.start()

    [(source, target)] = given
    assert target == note
    assert source != note
    assert source.parent == note.parent
    assert str(os.getpid()) in source.name
    assert note.read_bytes() == before
    assert popen.calls == []


@pytest.mark.parametrize(
    "cache",
    ["folder\r", "folder\udcff", "\u00fcber \u6f22"],
    ids=["carriage return", "lone surrogate", "not ASCII"],
)
def test_any_cache_folder_makes_one_plain_line(note, popen, monkeypatch, cache):
    monkeypatch.setenv("NUMBA_CACHE_DIR", cache)

    compile_ahead.start()
    assert len(popen.calls) == 1
    compile_ahead.start()
    assert len(popen.calls) == 1

    assert note.read_bytes().isascii()
    assert lines(note) == [line(cache=cache), "started"]


def test_a_note_that_is_half_written_is_removed(note, popen, monkeypatch):
    def half(path, *args, **kwargs):
        path.write_bytes(b"optivibe")
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", half)

    compile_ahead.start()

    assert popen.calls == []
    assert list(note.parent.iterdir()) == []


def test_a_process_that_cannot_be_started_is_passed_over(note, monkeypatch):
    tried = []

    def refused(command, **options):
        tried.append(command)
        raise OSError("no more processes")

    monkeypatch.setattr(subprocess, "Popen", refused)

    compile_ahead.start()

    assert tried == [COMMAND]


def test_a_package_without_metadata_is_passed_over(note, popen, monkeypatch):
    missing = fail(metadata.PackageNotFoundError("numba"))
    monkeypatch.setattr(metadata, "version", missing)

    compile_ahead.start()

    assert popen.calls == []
    assert not note.exists()


def test_a_thread_that_cannot_be_started_is_passed_over(popen, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", fail(RuntimeError("no thread")))
        compile_ahead.start()

    assert len(popen.calls) == 1


@pytest.mark.parametrize("error", [TypeError, ImportError])
def test_a_note_that_cannot_be_made_is_passed_over(popen, monkeypatch, caplog, error):
    monkeypatch.setattr(compile_ahead, "_note", fail(error("broken")))
    caplog.set_level(logging.DEBUG, logger=compile_ahead.__name__)

    compile_ahead.start()

    assert popen.calls == []
    [record] = [r for r in caplog.records if r.name == compile_ahead.__name__]
    assert record.levelno == logging.DEBUG
    assert record.exc_info[0] is error


@pytest.mark.parametrize("executable", ["", None])
def test_without_a_python_to_run_nothing_happens(note, popen, monkeypatch, executable):
    monkeypatch.setattr(sys, "executable", executable)

    compile_ahead.start()

    assert popen.calls == []
    assert not note.parent.exists()


def test_the_note_names_what_was_compiled(note, monkeypatch):
    first = line()

    def upgraded_meanwhile():
        monkeypatch.setattr(metadata, "version", lambda name: "9.9")

    monkeypatch.setattr(os, "nice", lambda step: None, raising=False)
    monkeypatch.setattr(compile_ahead, "compile_tracing", upgraded_meanwhile)

    compile_ahead.main()

    assert lines(note) == [first, "done"]


@pytest.mark.parametrize("refused", [False, True], ids=["nice", "nice refused"])
@pytest.mark.parametrize("system", ["win32", "linux", "darwin"])
def test_main_lowers_its_priority_traces_and_marks_the_note(
    note, popen, monkeypatch, system, refused
):
    order = []

    def nice(step):
        order.append(("nice", step))
        if refused:
            raise OSError("not allowed")

    def traces():
        order.append(("traces", lines(note)))

    first = line()
    put(note, first, "started")
    monkeypatch.setattr(os, "nice", nice, raising=False)
    monkeypatch.setattr(compile_ahead, "compile_tracing", traces)
    monkeypatch.setattr(sys, "platform", system)

    compile_ahead.main()

    before = [] if system == "win32" else [("nice", 19)]
    assert order == [*before, ("traces", [first, "started"])]
    assert lines(note) == [first, "done"]
    compile_ahead.start()
    assert popen.calls == []


def test_traces_that_fail_leave_the_note_at_started(note, monkeypatch):
    first = line()
    put(note, first, "started")
    monkeypatch.setattr(os, "nice", lambda step: None, raising=False)
    monkeypatch.setattr(compile_ahead, "compile_tracing", fail(RuntimeError("no")))

    with pytest.raises(RuntimeError):
        compile_ahead.main()

    assert lines(note) == [first, "started"]


def test_main_passes_over_a_note_it_cannot_write(note, monkeypatch):
    traced = []
    monkeypatch.setattr(os, "nice", lambda step: None, raising=False)
    monkeypatch.setattr(os, "replace", fail(OSError("read only")))
    monkeypatch.setattr(compile_ahead, "compile_tracing", lambda: traced.append(1))

    compile_ahead.main()

    assert traced == [1]
    assert not note.exists()


@pytest.fixture
def traces(monkeypatch):
    """What each call of ``Optic.trace_generic`` got, and the lens it got it on."""
    seen = []

    def trace_generic(lens, Hx, Hy, Px, Py, wavelength):
        aperture = lens.surfaces[1].aperture
        inner = getattr(aperture, "aperture", None)
        seen.append(
            {
                "aperture": type(aperture),
                "inner": (type(inner), getattr(inner, "r_max", None)),
                "types": (Px.dtype, Py.dtype),
                "asphere": any(
                    isinstance(surface.geometry, EvenAsphere)
                    for surface in lens.surfaces
                ),
                "surfaces": len(lens.surfaces),
                "rays": (Hx, Hy, Px.tolist(), Py.tolist(), wavelength),
            }
        )

    monkeypatch.setattr(Optic, "trace_generic", trace_generic)
    return seen


def check(seen):
    rays = (0.0, 0.0, [0.0, 0.0, 0.0], np.linspace(-1.0, 1.0, 3).tolist(), 0.55)
    assert [call["rays"] for call in seen] == [rays] * 3
    triplet, unclipped, asphere = seen
    assert triplet["aperture"] is type(None)
    assert unclipped["aperture"] is UnclippedAperture
    assert unclipped["inner"] == (RadialAperture, 100.0)
    assert [call["types"] for call in seen] == [(np.float64, np.float64)] * 3
    assert triplet["surfaces"] == unclipped["surfaces"] == 8
    assert [call["asphere"] for call in seen] == [False, False, True]


def test_three_lenses_are_traced_in_the_order_of_their_use(traces):
    compile_ahead.compile_tracing()

    check(traces)


@pytest.mark.filterwarnings("ignore:.*found in sys.modules:RuntimeWarning")
def test_the_module_run_as_a_script(note, traces, monkeypatch):
    monkeypatch.setattr(os, "nice", lambda step: None, raising=False)

    runpy.run_module("optivibe_optiland.compile_ahead", run_name="__main__")

    check(traces)
    assert lines(note) == [line(), "done"]


@pytest.fixture
def server(monkeypatch):
    """``create_server``, its ``run`` and ``start`` note their calls."""
    from optivibe_optiland import server as server_module

    order = []

    class Server:
        def run(self):
            order.append("run")

    def create_server(root):
        order.append("create")
        return Server()

    monkeypatch.setattr(server_module, "create_server", create_server)
    monkeypatch.setattr(compile_ahead, "start", lambda: order.append("start"))
    return order


def test_the_server_starts_it_once_it_is_made(tmp_path, server):
    assert __main__.main(["--root", str(tmp_path)]) == 0

    assert server == ["create", "start", "run"]


def test_a_root_that_is_no_folder_starts_nothing(tmp_path, server):
    with pytest.raises(SystemExit):
        __main__.main(["--root", str(tmp_path / "missing")])

    assert server == []


def test_importing_it_imports_neither_optiland_nor_numba():
    code = (
        "import sys, optivibe_optiland.compile_ahead;"
        "print(sorted({'optiland', 'numba'} & set(sys.modules)))"
    )
    said = subprocess.run(
        [sys.executable, "-P", "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )

    assert said.stdout.strip() == "[]"
