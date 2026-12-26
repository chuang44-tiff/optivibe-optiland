"""The real design server, with each run held so a test can cancel it.

``python esc_server.py ROOT HOLD`` serves ROOT over stdio like
``python -m optivibe_optiland``. An optimize run waits inside its first step,
and a Monte Carlo run inside its first trial; the run is Optiland's own before
and after the wait. The wait of the k-th run ends when its cancel token is set,
when the test makes ``ROOT/release-k``, or after HOLD seconds.

``ROOT/runs.log`` gets, in order:

- ``token <already cancelled>`` for each token made;
- ``running`` when a run reaches its wait, and ``hold ended: <cancel, release
  or time>`` when it leaves it;
- ``call N waiting`` before the N-th tool call asks for the session lock,
  ``call N cancel seen`` when its token is set, and at the end of its turn
  ``call N refused`` if it was turned away as cancelled, else ``call N done``.

Nothing here is a test: pytest collects nothing from it.
"""

from __future__ import annotations

import contextlib
import itertools
import sys
import threading
import time
from pathlib import Path

from optivibe_optiland import __main__, session
from optivibe_optiland.design import tolerance


def _main(root: str, hold_seconds: float) -> int:
    log = Path(root) / "runs.log"
    tokens = []
    make_token = session._new_cancel_token
    on_step = session._StepObserver.on_step
    monte_carlo_run = tolerance.MonteCarlo.run

    exclusive = session.DesignSession._exclusive
    writing = threading.Lock()
    calls = itertools.count(1)
    holds = itertools.count(1)
    local = threading.local()

    def note(line):
        with writing, log.open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    @contextlib.contextmanager
    def marked_exclusive(self):
        if getattr(local, "inside", False):
            with exclusive(self):
                yield
            return
        call = next(calls)
        token = session.CALL_TOKEN.get()
        over = threading.Event()

        def watch():
            while not over.wait(0.02):
                if token.cancelled:
                    note(f"call {call} cancel seen")
                    return

        note(f"call {call} waiting")
        if token is not None:
            threading.Thread(target=watch, daemon=True).start()
        local.inside = True
        outcome = "done"
        try:
            with exclusive(self):
                yield
        except ValueError as exc:
            if str(exc).startswith("[cancelled]"):
                outcome = "refused"
            raise
        finally:
            note(f"call {call} {outcome}")
            local.inside = False
            over.set()

    def new_token():
        tokens.append(make_token())
        note(f"token {tokens[-1].cancelled}")
        return tokens[-1]

    def hold():
        release = Path(root) / f"release-{next(holds)}"
        note("running")
        end = time.monotonic() + hold_seconds
        reason = "time"
        while time.monotonic() < end:
            if tokens[-1].cancelled:
                reason = "cancel"
                break
            if release.exists():
                reason = "release"
                break
            time.sleep(0.02)
        note(f"hold ended: {reason}")

    def held_step(self, state):
        on_step(self, state)
        if self.iterations == 1:
            hold()

    def held_run(self, *args, callback, **kwargs):
        first = [True]

        def wrapped(index, total, row):
            if first[0]:
                first[0] = False
                hold()
            callback(index, total, row)

        return monte_carlo_run(self, *args, callback=wrapped, **kwargs)

    session.DesignSession._exclusive = marked_exclusive
    session._new_cancel_token = new_token
    session._StepObserver.on_step = held_step
    tolerance.MonteCarlo.run = held_run
    return __main__.main(["--root", root])


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1], float(sys.argv[2])))
