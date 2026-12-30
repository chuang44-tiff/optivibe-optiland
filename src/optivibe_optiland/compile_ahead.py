"""Compile Optiland's ray tracing once after an installation.

Optiland compiles its ray tracing with numba when a trace first needs it and
keeps the result on disk, so the first traced answer after an installation waits
for it. The server has that done ahead: it starts one process at low priority,
which traces small lenses and ends. A note in Optiland's folder says that this
was started or is done, so that later starts start nothing.
"""

from __future__ import annotations

import contextlib
import logging
import os
import platform
import subprocess
import sys
import threading
import time
from importlib import metadata
from pathlib import Path

_LOGGER = logging.getLogger(__name__)

_PATIENCE = 600  # seconds a started process has before another one is tried


def _note() -> tuple[Path, str]:
    """The note's file and the line it begins with for this installation."""
    import optiland

    # numba keeps its files in such folders of this package: what happens to
    # them with the installation happens to the note as well.
    path = Path(optiland.__file__).parent / "__pycache__" / "optivibe-compiled.txt"
    versions = ", ".join(
        f"{name} {metadata.version(name)}"
        for name in ("optivibe-optiland", "optiland", "numba")
    )
    line = (
        f"{versions}, Python {platform.python_version()}, {platform.machine()}, "
        # one line of plain characters, whatever the value holds
        f"cache {ascii(os.environ.get('NUMBA_CACHE_DIR', ''))}"
    )
    return path, line


def _write(path: Path, line: str, state: str) -> None:
    """Replace the note in one step, so that nobody reads half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_name(f"{path.name}.{os.getpid()}")
    try:
        beside.write_text(f"{line}\n{state}\n", encoding="utf-8")
        os.replace(beside, path)
    except Exception:
        with contextlib.suppress(OSError):
            beside.unlink(missing_ok=True)
        raise


def _wanted(path: Path, line: str) -> bool:
    """Whether the note leaves the compiling still to be started."""
    try:
        said = path.read_text(encoding="utf-8").splitlines()
        if said == [line, "started"]:
            # abs: a clock a little off must not make a fresh note look old
            return not abs(time.time() - path.stat().st_mtime) < _PATIENCE
    except (OSError, UnicodeDecodeError):
        return True
    return said != [line, "done"]


def start() -> None:
    """Start the compiling in a process of its own, unless the note says not to.

    Nothing is raised and nothing waits for the process: without it, or when it
    fails, the first traced answer compiles what it needs, as ever.
    """
    try:
        if not sys.executable:
            return
        path, line = _note()
        if not _wanted(path, line):
            return
        # before the process: where no note can be written, nothing is started
        _write(path, line, "started")
        if sys.platform == "win32":
            flags = (
                subprocess.CREATE_NO_WINDOW
                | subprocess.CREATE_NEW_PROCESS_GROUP
                | subprocess.IDLE_PRIORITY_CLASS
            )
            options = {"creationflags": flags}
        else:
            options = {"start_new_session": True}
        process = subprocess.Popen(
            [sys.executable, "-P", "-m", "optivibe_optiland.compile_ahead"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,  # the server's stdout is the protocol
            stderr=subprocess.DEVNULL,
            cwd=sys.prefix,  # neither the lens folder nor the client's
            **options,
        )
        # collects the exit code, so that no zombie stays
        threading.Thread(target=process.wait, daemon=True).start()
    except Exception:  # whatever goes wrong here, the server has to run
        _LOGGER.debug("Compiling ahead was not started", exc_info=True)


def compile_tracing() -> None:
    """Trace small lenses, which compiles what the first answers need.

    Run in a fresh process, where Optiland is on NumPy in double precision. No test
    sees that these traces still compile enough: check it by hand whenever the
    pinned Optiland changes.
    """
    import optiland.backend as be
    from optiland.physical_apertures import RadialAperture, UnclippedAperture
    from optiland.samples.objectives import CookeTriplet
    from optiland.samples.simple import AsphericSinglet

    unclipped = CookeTriplet()
    unclipped.surfaces[1].aperture = UnclippedAperture(RadialAperture(r_max=100.0))
    # in the order of their use
    for lens in (CookeTriplet(), unclipped, AsphericSinglet()):
        lens.trace_generic(
            0.0,
            0.0,
            Px=be.zeros(3),
            Py=be.linspace(-1.0, 1.0, 3),
            wavelength=0.55,
        )


def main() -> None:
    """Compile at low priority, then mark the note as done."""
    if sys.platform != "win32":  # on Windows the server's flags set the priority
        with contextlib.suppress(OSError):
            os.nice(19)
    path, line = _note()  # first: the note names the versions that are compiled
    compile_tracing()
    with contextlib.suppress(OSError):
        _write(path, line, "done")


if __name__ == "__main__":
    main()
