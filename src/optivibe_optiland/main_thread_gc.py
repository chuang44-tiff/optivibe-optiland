"""Python's cyclic collection on the main thread only.

A cyclic collection runs on whatever thread happens to allocate, and destroys
there the Qt objects it finds. In a program with several Python threads a Qt
object must not be destroyed off the main thread, because that can crash the
process or hang it: the main thread waits in ``connect`` for a Qt mutex and
holds the interpreter lock, while the other thread holds the mutex and waits for
the lock. So :func:`switch_off` ends automatic collection and a timer on the main
thread calls :meth:`MainThreadCollector.tick` instead.

A young cycle waits one tick, an older one for a pause of ``QUIET_TICKS`` ticks
or at most ``BUSY_TICKS`` busy ones. While the main thread works in one piece (a
script in the window's console) nothing is collected.

Only the standard library is used, so that a test can replace ``gc`` here.
"""

from __future__ import annotations

import gc
import threading

#: Milliseconds between two ticks.
TICK_MS = 250
#: This many new objects since the last collection make a tick a busy one.
BUSY_OBJECTS = 2000
#: The busy tick since the last full collection that is a full one itself.
BUSY_TICKS = 40
#: Quiet ticks in a row after which what busy ticks left is collected.
QUIET_TICKS = 8


def switch_off() -> None:
    """Switch automatic collection off for good, and freeze what exists.

    Call it before the first window or thread. There is no way back in this
    process, since a window's threads may outlive everything else in it. What
    exists is collected once and frozen, so that later collections do not walk
    through the imports again.

    Where collection is off already, nothing happens: such a process may have
    windows by now, whose objects must not be frozen.
    """
    if not gc.isenabled():
        return
    gc.disable()
    gc.collect()
    gc.freeze()


class MainThreadCollector:
    """What a timer of the main thread calls every ``TICK_MS``."""

    def __init__(self) -> None:
        """Start with nothing to collect."""
        self._busy = 0  # busy ticks since the last full collection
        self._quiet = 0  # quiet ticks since the last busy one
        self._inside = False

    def tick(self) -> None:
        """Collect what is due; nothing on another thread or within a tick."""
        if self._inside or threading.current_thread() is not threading.main_thread():
            return
        self._inside = True
        try:
            gc.disable()  # something run in the window may have switched it on
            if gc.get_count()[0] >= BUSY_OBJECTS:
                self._quiet = 0
                self._busy += 1
                if self._busy < BUSY_TICKS:
                    gc.collect(0)
                    return
            else:
                self._quiet += 1
                if self._quiet < QUIET_TICKS or not self._busy:
                    return
            self._busy = self._quiet = 0  # first: collect() may raise
            gc.collect()
        finally:
            self._inside = False
