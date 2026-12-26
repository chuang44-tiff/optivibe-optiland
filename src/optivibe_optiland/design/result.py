"""Result types shared by the verification and grading helpers.

Every helper returns a ``verdict`` of ``pass``, ``fail`` or ``refused`` together with a
``why``. ``refused`` means the helper cannot stand behind a number or a judgement and
says so; it is never the same as ``fail``.
"""

from __future__ import annotations

import functools
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, ParamSpec, TypeVar

import optiland.backend as be
from numba.core.errors import NumbaIRAssumptionWarning

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

__all__ = [
    "Check",
    "GlassEdge",
    "SystemReport",
    "Verdict",
    "numpy_backend",
    "on_numpy",
]

Verdict = Literal["pass", "fail", "refused"]


@dataclass(frozen=True)
class Check:
    """One named check inside a system report.

    Attributes:
        name: Stable identifier, for example ``"scope"`` or ``"edge_thickness_s3"``.
        verdict: ``"pass"``, ``"fail"`` or ``"refused"``.
        why: Human-readable reason, naming the surface, field or wavelength involved.
    """

    name: str
    verdict: Verdict
    why: str


@dataclass(frozen=True)
class GlassEdge:
    """The edge of one glass, as its ``edge_thickness_s<k>`` check reads it.

    Attributes:
        surface: The front surface of the glass.
        edge_mm: The edge thickness in mm; None when the centre thickness is not
            above 0, the sag raises or the edge is not finite.
        where: Where it was read, in the words of the check; "" without a value.
    """

    surface: int
    edge_mm: float | None
    where: str


@dataclass(frozen=True)
class SystemReport:
    """Outcome of :func:`optivibe_optiland.design.verify.verify_system`.

    Attributes:
        verdict: ``"pass"`` only if no check failed or was refused.
        why: One-line summary of the verdict.
        checks: Every check that ran, in order.
        warnings: Non-fatal findings; each starts with a short code, for example
            ``"stop_on_first_surface: ..."``.
        vignetted_fraction: Fraction of hexapolar pupil rays with zero intensity at the
            image, keyed by fraction of the lens's own maximum field (0.0, 0.7, 1.0), at
            the primary wavelength.
        semi_diameters: Traced clear semi-diameter in mm per surface index, from the
            unvignetted rays. On a lens with paraxial ray aiming they are of the
            beam that fills the real stop (those of the robust ray aiming when it
            loses no ray, else per surface the larger of it and the paraxial; the
            paraxial alone when the warnings hold ``real_aiming``); else of the
            lens's own aiming. The lens is never modified.
        glass_edges: One entry per glass, in surface order; empty when the lens
            has no glass or was not traced.
    """

    verdict: Verdict
    why: str
    checks: tuple[Check, ...]
    warnings: tuple[str, ...]
    vignetted_fraction: Mapping[float, float]
    semi_diameters: Mapping[int, float]
    glass_edges: tuple[GlassEdge, ...] = ()


_P = ParamSpec("_P")
_R = TypeVar("_R")


@contextmanager
def numpy_backend() -> Iterator[None]:
    """Run the enclosed block on the NumPy backend, then restore the caller's backend.

    Verdicts are only defined on NumPy. The previous backend is put back even when the
    block raises, so a helper never leaves a PyTorch caller on NumPy.
    """
    previous = be.get_backend()
    be.set_backend("numpy")
    try:
        # A numba kernel gives this warning when it is compiled; silence it for the
        # block only, never process-wide.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=NumbaIRAssumptionWarning)
            yield
    finally:
        be.set_backend(previous)


def on_numpy(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """Decorate a public helper so that it runs inside :func:`numpy_backend`."""

    @functools.wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with numpy_backend():
            return func(*args, **kwargs)

    return wrapper
