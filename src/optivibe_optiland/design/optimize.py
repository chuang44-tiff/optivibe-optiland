"""Run an Optiland optimization and verify it, restoring the lens if not better.

An optimizer's success flag speaks of the merit, not of the lens: rays that fail
count as a large finite penalty. So the verdict here never rests on it: the merit
is recomputed afterwards and the lens is re-verified.

A zoom is run on one lens per position, joined by the caller's pickups:
with ``positions`` every one of them is compared after a restore and verified,
each with the largest semi-diameter of a surface over all of them.

The ``"dls"`` optimizer is Optiland's own damped least squares, run through
``optiland.optimization.minimize``. A ``max_seconds`` budget stops it between
steps through :class:`_WallClock`, a person watching in the GUI stops it at its
next evaluation through a ``cancel_token``, and the outcome says how the run
ended.

Importing this module registers the operand ``lateral_color`` in Optiland's
``operand_registry``. :class:`LateralColorBlock` is the same quantity as one row
of a residual block, whose chief rays are traced with the other rays of the
merit.

:func:`scale_by_effect` is a step before a run: it scales every variable of a
problem by what it does to the merit rows.
"""

from __future__ import annotations

import contextlib
import math
import numbers
import time
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import optiland.backend as be
from optiland import operand_registry
from optiland.optimization import (
    BundleRequest,
    LeastSquares,
    OptimizationProblem,
    OptimizerGeneric,
    ResidualBlock,
    minimize,
)
from optiland.optimization.evaluators import FiniteDiffEvaluator
from optiland.optimization.scaling import Scaler
from optiland.optimization.state import OptimizationResult, OptimizationState
from optiland.optimization.stopping import StoppingBase

from optivibe_optiland.design.result import Verdict, on_numpy
from optivibe_optiland.design.verify import (
    largest_semi_diameters,
    trace_beams,
    verify_system,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from optiland.optic import Optic
    from optiland.optimization import BlockContext, CancelToken, Observer

__all__ = [
    "CurvatureScaler",
    "LateralColorBlock",
    "OptimizeOutcome",
    "merit_no_worse",
    "optimize_and_verify",
    "scale_by_effect",
]


_REL = 1e-9
_ABS = 1e-12
# A wavelength this close to the primary (um) is the primary: the row would be 0.
_SAME_COLOR_UM = 1e-9
# A row of iterative aiming agrees with the robust one within this bound:
# _AIM_ABS + _AIM_REL * abs(robust row).
_AIM_ABS = 1e-6
_AIM_REL = 1e-4
# A variable is scaled as if it had at least this part of the largest effect.
_LEAST_EFFECT = 1e-3
# Optiland's decenter variable applies its scaler twice to its value, its NURBS
# variables not at all, and all of them once to the bounds: a new scaler would put
# the bounds in the wrong place, so these keep theirs.
_OWN_SCALING = ("decenter", "nurbs_control_point", "nurbs_weight")


def _checked_primary(optic: Optic, wavelength: float, axis: str) -> Any:
    """Return the lens's primary wavelength, or refuse the color or the axis.

    Raises:
        ValueError: For another ``axis`` than x or y, for a ``wavelength`` that
            is not a finite number above 0, and for the primary wavelength
            itself.
    """
    if axis not in ("x", "y"):
        raise ValueError(f"lateral_color: axis must be 'x' or 'y', got {axis!r}")
    if (
        isinstance(wavelength, bool)
        or not isinstance(wavelength, numbers.Real)
        or not math.isfinite(wavelength)
        or wavelength <= 0
    ):
        raise ValueError(
            "lateral_color: wavelength must be a finite number above 0 (um), "
            f"got {wavelength!r}"
        )
    primary = optic.primary_wavelength
    if abs(wavelength - primary) <= _SAME_COLOR_UM:
        raise ValueError(
            f"lateral_color: wavelength {wavelength!r} is the primary; the value "
            "would always be 0, so give another wavelength"
        )
    return primary


def _lateral_color(
    optic: Optic,
    Hx: float,
    Hy: float,
    wavelength: float,
    axis: Literal["x", "y"] = "y",
) -> Any:
    """The operand ``lateral_color``: one color's chief-ray height minus the primary's.

    The chief ray is traced on the image surface at ``wavelength`` and at the
    lens's primary, and each height is read as Optiland's ``real_x_intercept``
    and ``real_y_intercept`` operands read it. The ray's intensity is not looked
    at.

    Args:
        optic: The lens.
        Hx: Normalized x field coordinate.
        Hy: Normalized y field coordinate.
        wavelength: The color compared with the primary, in um.
        axis: ``"y"`` or ``"x"``, the image coordinate compared (global frame).

    Returns:
        The signed difference in mm, as the backend gives it; NaN when a chief
        ray misses.

    Raises:
        ValueError: For another ``axis``, for a ``wavelength`` that is not a
            finite number above 0, and for the primary wavelength itself.
    """
    primary = _checked_primary(optic, wavelength, axis)
    heights = []
    for color in (wavelength, primary):
        optic.trace_generic(Hx, Hy, 0.0, 0.0, color)
        heights.append(getattr(optic.surfaces, axis)[-1, 0])
    return heights[0] - heights[1]


# overwrite only our own function (a reload), so that Optiland's ValueError speaks
# if it has the name itself one day
operand_registry.register(
    "lateral_color",
    _lateral_color,
    overwrite=getattr(operand_registry.get("lateral_color"), "__module__", None)
    == __name__,
)


class CurvatureScaler(Scaler):
    """Give the optimizer a curvature, 10 / R, for a radius variable in mm.

    The factor 10 is that of Optiland's ``reciprocal_radius``. The bounds, in mm,
    stand on its own side of 0, the side ``negative`` names: a bound on the wrong
    side is a ValueError, also a 0 there. Bounds on both sides of 0 are not for
    it. Without bounds the radius may pass through flat.

    Attributes:
        negative: Whether the radius is on the negative side, so that a flat
            surface reads -inf and stays on that side.
    """

    def __init__(self, negative: bool = False) -> None:
        """Take the side of the radius.

        Args:
            negative: Whether the radius is on the negative side.
        """
        self.negative = negative

    def scale(self, value: Any) -> Any:
        """Return 10 / ``value``: 0 for an infinite radius, inf for a radius of 0."""
        return 10.0 / value if value != 0 else math.inf

    def inverse_scale(self, scaled_value: Any) -> Any:
        """Return the radius of a scaled number; 0 is flat on the side kept."""
        if scaled_value == 0:
            return -math.inf if self.negative else math.inf
        return 10.0 / scaled_value

    def transform_bounds(
        self, min_val: float | None, max_val: float | None
    ) -> tuple[float | None, float | None]:
        """Return the bounds in mm as bounds of the curvature, which turns them round.

        Args:
            min_val: The smallest radius in mm, or None.
            max_val: The largest radius in mm, or None.

        Returns:
            The lower and upper bound of the scaled number; (None, None) without
            bounds.

        Raises:
            ValueError: For a bound on the other side of 0.
        """
        if min_val is None and max_val is None:
            return None, None
        if self.negative:
            wrong = (min_val is not None and min_val >= 0) or (
                max_val is not None and max_val > 0
            )
        else:
            wrong = (min_val is not None and min_val < 0) or (
                max_val is not None and max_val <= 0
            )
        if wrong:
            side = "negative" if self.negative else "positive"
            msg = f"bounds {min_val} to {max_val} mm are not on the {side} side of 0"
            raise ValueError(msg)
        if self.negative:
            low = 10.0 / max_val if max_val else None
            return low, 0.0 if min_val is None else 10.0 / min_val
        high = 10.0 / min_val if min_val else None
        return 0.0 if max_val is None else 10.0 / max_val, high

    @property
    def monotonic(self) -> bool:
        """False: a larger radius is a smaller number."""
        return False


class _EffectScaler(Scaler):
    """The numbers and bounds of another scaler, multiplied by a variable's effect."""

    def __init__(self, own: Scaler, effect: float) -> None:
        self.own = own
        self.effect = effect

    def scale(self, value: Any) -> Any:
        return self.own.scale(value) * self.effect

    def inverse_scale(self, scaled_value: Any) -> Any:
        return self.own.inverse_scale(scaled_value / self.effect)

    def transform_bounds(
        self, min_val: float | None, max_val: float | None
    ) -> tuple[float | None, float | None]:
        low, high = self.own.transform_bounds(min_val, max_val)
        return (
            None if low is None else low * self.effect,
            None if high is None else high * self.effect,
        )

    @property
    def monotonic(self) -> bool:
        return self.own.monotonic


class LateralColorBlock(ResidualBlock):
    """One color's chief-ray height minus the primary's, weighted, as one row.

    The rays are the chief rays of the operand ``lateral_color``, read on the
    image surface. They are asked of the merit's evaluator, so with batching
    they join the traces the default merit makes anyway.

    A block holds one row only. When a row fails in every trial of a step,
    Optiland's solver drops block rows for the rest of the run, but never the
    last rows of a block; so a color row of its own is never dropped, and a
    failing chief ray makes the solver reject the step.

    Attributes:
        optic: The lens.
        Hx: Normalized x field coordinate.
        Hy: Normalized y field coordinate.
        wavelength: The color compared with the primary, in um.
        axis: ``"y"`` or ``"x"``, the image coordinate compared (global frame).
        weight: What the difference in mm is multiplied by.
    """

    def __init__(
        self,
        optic: Optic,
        Hx: float,
        Hy: float,
        wavelength: float,
        axis: Literal["x", "y"],
        weight: float,
    ) -> None:
        """Take the row and the primary wavelength the lens has now.

        Args:
            optic: The lens.
            Hx: Normalized x field coordinate.
            Hy: Normalized y field coordinate.
            wavelength: The color compared with the primary, in um.
            axis: ``"y"`` or ``"x"``.
            weight: What the difference in mm is multiplied by.

        Raises:
            ValueError: For another ``axis``, for a ``wavelength`` that is not a
                finite number above 0 or is the primary, and for an ``Hx``,
                ``Hy`` or ``weight`` that is not a finite number.
        """
        primary = _scalar(_checked_primary(optic, wavelength, axis))
        for name, value in (("Hx", Hx), ("Hy", Hy), ("weight", weight)):
            number = isinstance(value, numbers.Real) and not isinstance(value, bool)
            if not number or not math.isfinite(value):
                raise ValueError(
                    f"lateral_color: {name} must be a finite number, got {value!r}"
                )
        self.optic = optic
        self.Hx = Hx
        self.Hy = Hy
        self.wavelength = wavelength
        self.axis = axis
        self.weight = weight
        # Both ask for x and y, Optiland's default: requests with equal rays
        # share the first one's trace, and another row may read the other axis.
        centre = be.array([0.0])
        self._requests = [
            BundleRequest(optic, color, Hx, Hy, centre, centre)
            for color in (wavelength, primary)
        ]

    def size(self) -> int:
        """Return the number of residual rows, 1."""
        return 1

    def trace_requests(self) -> list[BundleRequest]:
        """Return the two chief rays, of the color and of the primary."""
        return list(self._requests)

    def residuals(self, context: BlockContext) -> Any:
        """Return the weighted difference of the two heights on the image, in mm.

        Args:
            context: The traced rays of this evaluation.

        Returns:
            A 1-D array of one value, as the backend gives it; NaN when a chief
            ray fails.
        """
        color, primary = (
            context.read(request, self.axis) for request in self._requests
        )
        return self.weight * (color - primary)

    def describe(self) -> dict:
        """Return the summary of the row for Optiland's info printers."""
        return {
            "Kind": "lateral_color",
            "Hx": self.Hx,
            "Hy": self.Hy,
            "Wavelength": self.wavelength,
            "Axis": self.axis,
            "Weight": self.weight,
        }


@dataclass(frozen=True)
class OptimizeOutcome:
    """Result of :func:`optimize_and_verify`.

    Attributes:
        verdict: ``"pass"`` only if the merit is finite and no worse beyond
            rounding and the lens re-verifies; ``"fail"`` or ``"refused"``
            otherwise, in which case the lens has been restored.
        why: Reason for the verdict.
        merit_before: ``problem.sum_squared()`` before the run.
        merit_after: ``problem.sum_squared()`` recomputed after the run. It is
            ``merit_before``, not read again, after a STOP with no step, and after a
            ``"dls"`` run that accepted no step and whose ``x`` is exactly the
            start values (not with an ``index`` variable, which replaces its glass
            even then). ``None`` when the optimizer, the write-back after a STOP or
            the reading raised, and when a STOP with no step could not put the
            start back.
        optimizer_success: The optimizer's own ``success`` flag (the verdict does
            not rest on it); ``None`` if absent.
        optimizer_message: The optimizer's message.
        warnings: Non-fatal findings, for example ``stop_frozen: ...`` and the system
            warnings.
        stop_reason: How the ``"dls"`` run ended — ``"time_budget"``, ``"max_iter"``,
            ``"converged"``, ``"no_progress"``, ``"infeasible"``,
            ``"cancelled"`` (a person watching in the GUI pressed STOP) or
            ``"stopped"``; ``None`` for the other optimizers and when
            ``minimize`` itself raised.
        budget_reached: Whether the ``"dls"`` wall-clock criterion fired.
        iterations: ``result.nit`` of the ``"dls"`` run; ``None`` otherwise and when
            ``minimize`` itself raised.
        run_time_s: Seconds spent inside the ``"dls"`` call (until it raised, when it
            did); ``None`` for the other optimizers.
        restore_incomplete: Whether a restore left ``lens`` different from its start.
        quality_before: ``quality()`` where ``merit_before`` was read; ``None``
            without a ``quality`` function or when it raised.
        quality_after: ``quality()`` where ``merit_after`` was read, before any
            restore, and ``quality_before`` where ``merit_after`` was not read
            again; ``None`` also when ``merit_after`` is ``None`` or not finite.
        sizes: The semi-diameters in mm per surface that the check of a kept
            run used: on a zoom the largest over all positions, else the
            ``semi_diameters`` of the report the run is kept on; ``None`` for a
            run that is not kept.
        stopped_at_start: Whether STOP ended the run inside a step with none
            accepted, and the variables were put back at their start values.
        evaluations: The optimizer's count of residual evaluations of the
            ``"dls"`` run, also after a STOP (0 when no step was accepted);
            ``None`` for the other optimizers, when ``minimize`` itself raised
            and when the run has no count.
        failed_checks: The names of the checks with verdict ``"fail"`` of the
            report that threw the run away, on a zoom of the position ``why``
            names; empty for every other end.
    """

    verdict: Verdict
    why: str
    merit_before: float
    merit_after: float | None
    optimizer_success: bool | None
    optimizer_message: str
    warnings: tuple[str, ...]
    stop_reason: str | None = None
    budget_reached: bool = False
    iterations: int | None = None
    run_time_s: float | None = None
    restore_incomplete: bool = False
    quality_before: float | None = None
    quality_after: float | None = None
    sizes: Mapping[int, float] | None = None
    stopped_at_start: bool = False
    evaluations: int | None = None
    failed_checks: tuple[str, ...] = ()


def _scalar(value: object) -> float:
    return float(np.ravel(be.to_numpy(value))[0])


def merit_no_worse(before: float, after: float) -> bool:
    """Whether ``after`` is no worse than ``before``, for finite values.

    Rounding is allowed: writing a variable back with its own value can move a
    merit in its last digits.

    Args:
        before: The merit to compare with.
        after: The merit to judge.

    Returns:
        ``False`` also when either is NaN.
    """
    return after <= before + _REL * abs(before)


def _stands_at_start(result: object, start_values: list[float]) -> bool:
    """Whether ``result.x`` is exactly the start values; never raises.

    A missing or odd ``x``, or one of another shape, is not the start.
    """
    try:
        x = getattr(result, "x", None)
        if x is None:
            return False
        end = np.asarray(be.to_numpy(x), dtype=float)
        start = np.array([_scalar(value) for value in start_values], dtype=float)
        return np.array_equal(end, start)
    except Exception:  # noqa: BLE001 - then the merit is read, as for any run
        return False


def _physical(variable: Any) -> float:
    """The variable's value in the lens, unscaled: a thickness as the surface holds it.

    Optiland reads a thickness as a difference of positions, which can miss the
    last digit.
    """
    if variable.type == "thickness":
        return _scalar(variable.optic.surfaces[variable.surface_number].thickness)
    return _scalar(variable.variable.get_value())


def _clamp_round_off(problem: OptimizationProblem, x: object) -> None:
    """Set each variable that round-off left outside a bound to that bound.

    The optimizer clips its scaled number to the scaled bound, and the way back
    to the lens loses the last digits. Only a value whose scaled number is within
    the bound and which reads outside it is written; no band, no "near".

    Args:
        problem: The problem of the run.
        x: The optimizer's final scaled vector. Without one, or with one that
            is no array or has another length than the variables, nothing is
            done.
    """
    if x is None:
        return
    try:
        values = np.ravel(be.to_numpy(x))
    except TypeError:  # not an array, as from a stand-in for the optimizer
        return
    if len(values) != len(problem.variables):
        return
    changed = False
    for variable, number in zip(problem.variables, values, strict=True):
        if variable.min_val is None and variable.max_val is None:
            continue
        now = _physical(variable)
        low, high = variable.bounds
        scaled = _scalar(number)
        # a NaN is within nothing
        within = (low is None or scaled >= _scalar(low)) and (
            high is None or scaled <= _scalar(high)
        )
        # a flat surface on a bound of 0 curvature is no round-off
        if not within or not math.isfinite(now):
            continue
        if variable.min_val is not None and now < _scalar(variable.min_val):
            bound = variable.min_val
        elif variable.max_val is not None and now > _scalar(variable.max_val):
            bound = variable.max_val
        else:
            continue
        variable.variable.update_value(float(bound))
        changed = True
    if changed:
        problem.update_optics()


def _read_quality(quality: Callable[[], float] | None) -> float | None:
    """``quality()``, or ``None`` without one or when it raises: a run is never lost."""
    if quality is None:
        return None
    try:
        return float(quality())
    except Exception:  # noqa: BLE001 - a report only, never part of the verdict
        return None


def _normalize(node: Any) -> Any:
    """Make a ``to_dict()`` tree comparable (a ``Plane`` equals a flat sphere)."""
    if isinstance(node, dict):
        out = {k: _normalize(v) for k, v in node.items()}
        if out.get("type") == "Plane":
            out["type"] = "StandardGeometry"
            out["conic"] = 0.0
        radius = out.get("radius")
        if (
            out.get("type") == "StandardGeometry"
            and isinstance(radius, float)
            and math.isinf(radius)
        ):
            out["radius"] = math.inf
        return out
    if isinstance(node, np.ndarray):
        return (
            [_normalize(v) for v in node.tolist()]
            if node.ndim
            else _normalize(node.item())
        )
    if isinstance(node, (list, tuple)):
        return [_normalize(v) for v in node]
    if isinstance(node, np.generic):
        return _normalize(node.item())
    if isinstance(node, bool):
        return node
    if isinstance(node, (int, float)):
        return float(node)
    return node


def _diff(a: Any, b: Any, path: str, found: list[str]) -> None:
    """Collect the paths where two ``to_dict()`` trees differ (1e-9 rel / 1e-12 abs)."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b), key=str):
            if key not in a or key not in b:
                found.append(f"{path}.{key}")
            else:
                _diff(a[key], b[key], f"{path}.{key}", found)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            found.append(path)
        else:
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                _diff(x, y, f"{path}[{i}]", found)
    elif (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        if a == b or (math.isnan(a) and math.isnan(b)):
            return
        if not (math.isfinite(a) and math.isfinite(b)) or abs(a - b) > max(
            _REL * abs(a), _ABS
        ):
            found.append(path)
    elif a != b:
        found.append(path)


def _differences(before: dict, after: dict) -> list[str]:
    found: list[str] = []
    _diff(_normalize(before), _normalize(after), "lens", found)
    return found


def _restore(
    problem: OptimizationProblem,
    start_values: list[float],
    snapshots: list[tuple[str, Optic, dict]],
) -> str:
    """Put every variable back; return a note if a lens differs from its snapshot.

    ``snapshots`` holds a prefix for the paths, the lens and its snapshot for
    every lens of the run: the one lens with an empty prefix, or every position.
    """
    try:
        for var, value in zip(problem.variables, start_values, strict=True):
            var.update(value)
        problem.update_optics()
        bad = [
            prefix + path
            for prefix, lens, snapshot in snapshots
            for path in _differences(snapshot, lens.to_dict())
        ]
    except Exception as exc:  # noqa: BLE001 - a restore error is reported, never raised
        return f"restore incomplete: {type(exc).__name__}: {str(exc)[:120]}"
    return (
        f"restore incomplete: {', '.join(bad[:8])} differ from the start" if bad else ""
    )


def _stop_frozen(
    problem: OptimizationProblem, lens: Optic, positions: tuple[Optic, ...] = ()
) -> str | None:
    """Return the ``stop_frozen`` text, or None when the stop can move.

    A thickness variable on ``lens`` or on any lens of ``positions`` counts.
    """
    try:
        stop = lens.surfaces.stop_index
    except ValueError:
        return None  # no stop: verify_system already fails
    n = len(lens.surfaces.surfaces)
    free = set()
    for var in problem.variables:
        number = var.kwargs.get("surface_number")
        ours = var.optic is lens or any(var.optic is view for view in positions)
        if ours and var.type == "thickness" and number is not None:
            free.add(number % n)
    if stop - 1 in free or stop in free:
        return None
    return (
        f"stop_frozen: no thickness variable on surface {stop - 1} or {stop} (the "
        "stop); "
        "the stop position cannot move relative to its neighbours"
    )


class _StopNow(BaseException):
    """STOP was pressed: leave ``minimize`` before its next evaluation.

    A ``BaseException``, because Optiland turns an ``Exception`` raised inside
    an evaluation into ``NaN`` rows and goes on; this passes, and Optiland's own
    ``finally`` blocks give back what the evaluation had open.
    """


@contextlib.contextmanager
def _asking(problem: OptimizationProblem, token: CancelToken | None) -> Iterator[None]:
    """Ask ``token`` at every ``update_optics`` of ``problem``, while open.

    Args:
        problem: The problem of the run. Its ``update_optics`` is replaced by
            an instance attribute, and what was there is back on the way out.
        token: The cancel token of the run; with ``None`` nothing is set.

    Yields:
        Nothing.

    Raises:
        _StopNow: From ``update_optics``, once ``token`` is cancelled.
    """
    if token is None:
        yield
        return
    own = problem.__dict__.get("update_optics")
    call = problem.update_optics

    def update_optics() -> None:
        """Update the optics, unless STOP was pressed."""
        if token.cancelled:
            raise _StopNow
        call()

    problem.update_optics = update_optics
    try:
        yield
    finally:
        if own is None:
            del problem.update_optics
        else:
            problem.update_optics = own


def _iterative_agrees(problem: OptimizationProblem, lenses: list[Optic]) -> bool:
    """Whether iterative aiming gives the rows of robust aiming.

    ``lenses`` hold robust aiming and come back with iterative aiming, whatever
    the answer; the caller puts their configs back.
    """
    robust = np.ravel(be.to_numpy(problem.residual_vector()))
    for lens in lenses:
        config = lens.ray_tracer.ray_aiming_config
        keys = {k: config[k] for k in ("max_iter", "tol") if k in config}
        lens.ray_tracer.set_aiming("iterative", **keys)
    try:
        iterative = np.ravel(be.to_numpy(problem.residual_vector()))
    except Exception:  # noqa: BLE001 - iterative aiming cannot trace these lenses
        return False
    return bool(
        iterative.shape == robust.shape
        and np.isfinite(robust).all()
        and np.isfinite(iterative).all()
        and (np.abs(iterative - robust) <= _AIM_ABS + _AIM_REL * np.abs(robust)).all()
    )


@contextlib.contextmanager
def _fast_aiming(problem: OptimizationProblem, lenses: list[Optic]) -> Iterator[None]:
    """Run a ``"dls"`` run on robust lenses with iterative aiming, while open.

    When every lens is ``"robust"`` and the rows of iterative aiming agree with
    its rows at the start, the lenses hold iterative aiming, with their own
    ``max_iter`` and ``tol``. Every lens's config is put back on the way out.

    Known limits: the start check does not prove that iterative aiming works all
    the way. A failed evaluation is a rejected step.

    Args:
        problem: The problem of the run, with rows on ``lenses``.
        lenses: Every lens of the run.

    Yields:
        Nothing.
    """
    # copies, here and on the way back: a change in place cannot reach them
    configs = [dict(lens.ray_tracer.ray_aiming_config) for lens in lenses]
    modes = [config.get("mode", "paraxial") for config in configs]
    try:
        if all(mode == "robust" for mode in modes) and not _iterative_agrees(
            problem, lenses
        ):
            for lens, config in zip(lenses, configs, strict=True):
                lens.ray_tracer.ray_aiming_config = dict(config)
        yield
    finally:
        for lens, config in zip(lenses, configs, strict=True):
            lens.ray_tracer.ray_aiming_config = dict(config)


class _WallClock(StoppingBase):
    """End a run once a wall-clock budget has been spent.

    Optiland asks a stopping criterion after every accepted step, so the budget
    bounds the run between steps, not a single evaluation. The budget is measured
    from the moment this object is built, which is immediately before
    ``minimize`` is called; :meth:`reset` does not restart it, it only keeps the
    state of the run, which Optiland updates in place at every accepted step.

    Attributes:
        max_seconds: The budget in seconds.
        clock: The seconds source, read at construction and at every check.
            ``None`` takes ``time.monotonic``, looked up here rather than bound
            as a default argument, so a test can patch this module's ``time``.
        start: What the clock read at construction.
        fired: Whether a check found the budget spent.
        state: The live state of the run; ``None`` until the first Jacobian is
            done.
    """

    def __init__(
        self, max_seconds: float, clock: Callable[[], float] | None = None
    ) -> None:
        """Take the budget and start the clock.

        Args:
            max_seconds: The budget in seconds.
            clock: Seconds source; ``None`` takes ``time.monotonic``.
        """
        self.max_seconds = max_seconds
        self.clock = time.monotonic if clock is None else clock
        self.fired = False
        self.state: OptimizationState | None = None
        self.start = self.clock()

    def reset(self, state: OptimizationState) -> None:
        """Keep the live state of the run.

        Args:
            state: The optimizer's state, the same object at every step.
        """
        self.state = state

    def should_stop(self, state: Any) -> tuple[bool, str | None]:
        """Return whether the budget is spent, and why.

        Args:
            state: The optimizer's state, unread here: only the clock matters.

        Returns:
            ``(True, "time budget")`` once the budget is spent, ``(False, None)``
            while it lasts.
        """
        if self.clock() - self.start >= self.max_seconds:
            self.fired = True
            return True, "time budget"
        return False, None


def _check_max_seconds(max_seconds: object) -> float:
    """Return ``max_seconds`` as a usable budget, or raise ``ValueError``.

    Args:
        max_seconds: The budget asked for. Any ``numbers.Real`` works, NumPy
            scalars included. A ``bool`` is refused: it would mean a budget of
            one or zero seconds.

    Returns:
        The budget as a float greater than 0.

    Raises:
        ValueError: When it is not a real number, is not finite, or is not
            greater than 0.
    """
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, numbers.Real):
        raise ValueError(f"max_seconds must be a real number, got {max_seconds!r}")
    budget = float(max_seconds)
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError(
            f"max_seconds must be finite and greater than 0, got {max_seconds!r}"
        )
    return budget


def _stays(number: Any, scaled: Any) -> bool:
    """Whether a number or bound that is finite and not 0 is still so when scaled."""
    if number is None:
        return True
    number = _scalar(number)
    if not math.isfinite(number) or number == 0:
        return True
    scaled = _scalar(scaled)
    return math.isfinite(scaled) and scaled != 0


def _set_effects(
    problem: OptimizationProblem, values: list[float], effects: list[float]
) -> None:
    """Multiply every variable's scaler by its effect: all of them, or none.

    ``initial_value``, which ``Variable.reset`` writes back, is a number of the
    scaler too and is multiplied with it. None is set when a start value, initial
    value or bound would not survive it.
    """
    new = []
    for variable, value, effect in zip(problem.variables, values, effects, strict=True):
        if variable.type in _OWN_SCALING:
            continue
        own = variable.variable.scaler
        ours = _EffectScaler(own, effect)
        limits = (variable.min_val, variable.max_val)
        initial = _scalar(variable.initial_value)
        was = (own.scale(value), initial, *own.transform_bounds(*limits))
        now = (ours.scale(value), initial * effect, *ours.transform_bounds(*limits))
        if not all(map(_stays, was, now)):
            return
        new.append((variable, ours, initial * effect))
    for variable, ours, initial in new:
        variable.variable.scaler = ours
        variable.initial_value = initial


@on_numpy
def scale_by_effect(
    problem: OptimizationProblem,
    lenses: list[Optic],
    cancel_token: CancelToken | None = None,
) -> tuple[int, bool]:
    """Scale every variable of ``problem`` by its effect on the merit rows.

    A step of its own, before :func:`optimize_and_verify`. One finite-difference
    Jacobian is taken at the start, under the aiming a ``"dls"`` run of these
    lenses would have, and the effect of a variable is the norm of its column,
    at least 1/1000 of the largest. Its scaler is replaced by one that multiplies
    the old one's numbers and bounds by the effect, so that every column starts
    at a norm of 1 or less; bounds stay what they are in the lens. The scalers
    stay on the problem. A decenter or NURBS variable keeps its own.

    The lens is given back with the values it had. An ``index`` variable replaces
    its catalog glass with a dispersionless model material here, as in a run.

    No scaler is set after a STOP or an exception, when the largest effect is 0
    or not finite, or when a value or bound would become 0 or infinite. It is not
    cut by a time limit.

    Args:
        problem: The problem of the run, with rows and variables on ``lenses``.
        lenses: Every lens of the run.
        cancel_token: Optiland's cancel token of the run. It is asked before the
            check of the aiming and at every evaluation of the Jacobian.

    Returns:
        The residual evaluations it took and whether STOP ended it; after a STOP
        the evaluation it interrupted is counted too.

    Raises:
        ValueError: For a problem that is already scaled.
    """
    if any(isinstance(v.variable.scaler, _EffectScaler) for v in problem.variables):
        raise ValueError("scale_by_effect: the problem is already scaled")
    if not len(problem.variables):
        return 0, False
    if cancel_token is not None and cancel_token.cancelled:
        return 0, True
    values = [_physical(variable) for variable in problem.variables]
    stopped = False
    try:
        with _fast_aiming(problem, lenses), _asking(problem, cancel_token):
            evaluator = FiniteDiffEvaluator(problem)
            x = evaluator.read_x()
            jacobian = evaluator.jacobian(x)
    except _StopNow:
        stopped = True
    finally:
        # by itself: Optiland's way back goes through the scaler
        for variable, value in zip(problem.variables, values, strict=True):
            variable.variable.update_value(value)
        problem.update_optics()
    if not stopped:
        # hypot neither overflows nor underflows on the way to a norm
        norms = [math.hypot(*column) for column in jacobian.T]
        least = _LEAST_EFFECT * max(norms)
        if 0 < least < math.inf:
            _set_effects(problem, values, [max(norm, least) for norm in norms])
    return evaluator.nfev, stopped


def _dls_stop_reason(
    clock: _WallClock | None, result: Any, cancel_token: CancelToken | None = None
) -> str:
    """Say how a ``"dls"`` run ended, in this helper's own words.

    Args:
        clock: The wall-clock criterion of the run, or None when there was none.
        result: What ``minimize`` returned.
        cancel_token: The token of the run, or None when it had none. A token
            that was cancelled wins over the clock: a STOP a person pressed
            counts even when the budget fired on the very same step.

    Returns:
        ``"cancelled"`` when ``cancel_token`` is set; else ``"time_budget"``
        when the criterion fired; else by ``getattr(result, "status", None)``:
        ``"max_iter"`` for 0 (Optiland ran out of residual evaluations),
        ``"converged"`` for 1..4 (one of its tolerances), ``"no_progress"``
        for -3, ``"infeasible"`` for -5, and ``"stopped"`` for -2, -4 and for
        a missing, null, bool or other status. Nothing here raises on an odd
        result.
    """
    if cancel_token is not None and cancel_token.cancelled:
        return "cancelled"
    if clock is not None and clock.fired:
        return "time_budget"
    status = getattr(result, "status", None)
    if not isinstance(status, numbers.Integral) or isinstance(status, (bool, np.bool_)):
        return "stopped"
    status = int(status)
    if status == 0:
        return "max_iter"
    if 1 <= status <= 4:
        return "converged"
    if status == -3:
        return "no_progress"
    if status == -5:
        return "infeasible"
    return "stopped"


@on_numpy
def optimize_and_verify(
    problem: OptimizationProblem,
    lens: Optic,
    optimizer: Literal["least_squares", "generic", "dls"] = "least_squares",
    *,
    method_choice: str | None = None,
    tol: float | None = None,
    maxiter: int | None = None,
    max_seconds: float | None = None,
    cancel_token: CancelToken | None = None,
    observers: list[Observer] | None = None,
    quality: Callable[[], float] | None = None,
    positions: dict[str, Optic] | None = None,
    after_run: Callable[[], str | None] | None = None,
    **kwargs: object,
) -> OptimizeOutcome:
    """Optimize, then keep a finite, verified result no worse beyond rounding.

    Both merits are ``problem.sum_squared()`` (the optimizer's own objective may weight
    differently). On any failure the lens is restored in place to its starting radii,
    thicknesses, conics and glasses (within 1e-9 relative) and the outcome says why.

    Args:
        problem: The optimization problem, with variables and operands on ``lens``.
        lens: The lens being optimized (modified in place, restored on failure).
        optimizer: ``"least_squares"``, ``"generic"`` or ``"dls"`` — Optiland's
            own damped least squares, run through
            :func:`optiland.optimization.minimize`.
        method_choice: SciPy method for ``"least_squares"``; ``None`` means ``"trf"``,
            which respects variable bounds (``"lm"`` has none). Not allowed with
            ``"generic"`` or ``"dls"``.
        tol: Passed to the optimizer when given; a small one, as ``1e-9``, lets it
            run longer.
        maxiter: Passed to the optimizer when given. For ``"dls"`` Optiland counts
            residual evaluations, the Jacobian's columns included, and a run
            can end a little over it.
        max_seconds: Wall-clock budget of the ``"dls"`` run, checked after every
            accepted step. Only allowed with ``"dls"``; ``None`` runs to the
            optimizer's own stopping point.
        cancel_token: Optiland's thread-safe cancel token of the run: a person
            watching in the GUI can press STOP and the run ends with
            ``stop_reason`` ``"cancelled"`` at the optimizer's next evaluation,
            with the lens of its last accepted step (with no step, the start);
            the check of the lens follows, which takes some seconds on a zoom.
            With hard constraints Optiland may have moved the point since the
            last accepted step, and the step counts. Only allowed with
            ``"dls"``.
        observers: Optiland observers of the run, notified of its start, its
            accepted steps and its end. Their ``on_end`` must not call
            ``update_optics``: after a STOP it would raise until ``minimize``
            has returned. Only allowed with ``"dls"``.
        quality: A second merit to report, read where each merit is read. It
            never takes part in the verdict.
        positions: The lenses of a zoom, name to lens, position 0 first and the
            object ``lens``; the problem holds their variables and pickups, and
            an operand on each, so that ``update_optics`` reaches them all. All
            of them are compared after a restore, a thickness variable on any of
            them frees the stop, and a kept run needs every one to verify: each
            traced once for its semi-diameters, then each judged with the
            largest of every surface over all. The warnings of that second
            pass, with the position's name in front, are added to a kept run.
        after_run: Called once, right after the merit and the quality after the
            run are read, whatever they are, before anything is judged or
            restored; not when the optimizer, a write-back or reading the merit
            raised, when a STOP with no step could not put the start back, nor
            when the start's merit is not finite. A text it returns is a reason
            not to keep the run, judged after the lens has verified; so is a
            raise in it.
        **kwargs: Passed on to the optimizer's ``optimize`` (to ``minimize`` for
            ``"dls"``).

    Raises:
        ValueError: For an unknown optimizer, for ``method_choice``,
            ``max_seconds``, ``cancel_token`` or ``observers`` on an optimizer
            that does not take them, and for a ``max_seconds`` that is not a
            finite number greater than 0, and for ``positions`` that is empty
            or does not begin with ``lens``.

    Returns:
        The outcome. ``verdict`` is ``"pass"``, ``"fail"`` or ``"refused"`` (the
        optimized lens is a system verify_system does not take). Only ``"dls"``
        fills ``stop_reason``, ``budget_reached``, ``iterations``, ``run_time_s``
        and ``evaluations``.
    """
    if optimizer not in ("least_squares", "generic", "dls"):
        raise ValueError(
            f"unknown optimizer {optimizer!r}; use 'least_squares', 'generic' or 'dls'"
        )
    if optimizer == "generic" and method_choice is not None:
        raise ValueError("method_choice only applies to the 'least_squares' optimizer")
    if optimizer == "dls" and method_choice is not None:
        raise ValueError("method_choice does not apply to the 'dls' optimizer")
    if max_seconds is not None and optimizer != "dls":
        raise ValueError("max_seconds only applies to the 'dls' optimizer")
    if cancel_token is not None and optimizer != "dls":
        raise ValueError("cancel_token only applies to the 'dls' optimizer")
    if observers is not None and optimizer != "dls":
        raise ValueError("observers only applies to the 'dls' optimizer")
    budget = _check_max_seconds(max_seconds) if max_seconds is not None else None
    if positions is not None and next(iter(positions.values()), None) is not lens:
        raise ValueError("positions must name the lens first, as position 0")
    if optimizer == "least_squares":
        kwargs["method_choice"] = method_choice or "trf"
    if tol is not None:
        kwargs["tol"] = tol
    if maxiter is not None:
        kwargs["maxiter"] = maxiter
    # deep copies: a snapshot shares no list or array with its lens
    views = {"": lens} if positions is None else positions
    snapshots = [
        (f"{name} " if name else "", view, _normalize(view.to_dict()))
        for name, view in views.items()
    ]
    start_values = [var.value for var in problem.variables]
    merit_before = _scalar(problem.sum_squared())
    quality_before = _read_quality(quality)
    notes: list[str] = []
    frozen = _stop_frozen(problem, lens, tuple(views.values()))
    if frozen:
        notes.append(frozen)
    if any(var.type == "index" for var in problem.variables):
        notes.append(
            "index_variable_replaces_glass: an index variable replaces a catalog glass "
            "with a "
            "dispersionless model material and cannot be undone"
        )
    if not math.isfinite(merit_before):
        return OptimizeOutcome(
            "fail",
            "the starting merit is not finite",
            merit_before,
            None,
            None,
            "",
            tuple(notes),
            quality_before=quality_before,
        )

    success: bool | None = None
    message = ""
    clock: _WallClock | None = None
    unmoved = False  # stopped with no step: the start stands, and its merits
    writing = 0  # the step whose lens is being written back after a STOP
    stood = False  # no step and every value as at the start: its merits stand
    reading = False  # the run is over and its merit is being read
    stop_reason: str | None = None
    iterations: int | None = None
    run_time_s: float | None = None
    evaluations: int | None = None
    started = time.monotonic()
    try:
        if optimizer == "dls":
            # Built here, not earlier: the budget runs from just before the call.
            # With a token it also keeps the state that a STOP goes back to.
            clock = None
            if budget is not None or cancel_token is not None:
                clock = _WallClock(math.inf if budget is None else budget)
            try:
                # Inside this ``try``: ``_restore`` compares each lens with its
                # snapshot, so the lens's own aiming has to be back by then.
                with (
                    _fast_aiming(problem, list(views.values())),
                    _asking(problem, cancel_token),
                ):
                    result = minimize(
                        problem,
                        "dls",
                        stop=clock,
                        disp=False,
                        cancel_token=cancel_token,
                        observers=observers,
                        **kwargs,
                    )
            except _StopNow:
                # Outside the ``with``: the optics can be written again.
                state = clock.state
                steps = 0 if state is None else state.iteration
                if steps:
                    # Set first: a write-back that raises is still a stopped run.
                    success, message = False, "cancelled by user"
                    stop_reason, iterations = "cancelled", steps
                    run_time_s = time.monotonic() - started
                    writing = steps
                    for var, value in zip(problem.variables, state.x, strict=True):
                        var.update(float(value))
                    problem.update_optics()
                    writing = 0
                else:
                    note = _restore(problem, start_values, snapshots)
                    if note:
                        return OptimizeOutcome(
                            "fail",
                            f"stopped with no step accepted; {note}",
                            merit_before,
                            None,
                            False,
                            "cancelled by user",
                            tuple(notes),
                            stop_reason="cancelled",
                            budget_reached=clock.fired,
                            iterations=0,
                            run_time_s=time.monotonic() - started,
                            restore_incomplete=True,
                            quality_before=quality_before,
                        )
                    unmoved = True
                    state = OptimizationState(
                        x=np.asarray(start_values, dtype=float).reshape(-1),
                        value=merit_before,
                    )
                # What Optiland's own end would have said, told to the observers
                # whose turn the raise has taken.
                result = OptimizationResult(
                    x=state.x,
                    fun=state.value,
                    success=False,
                    message="cancelled by user",
                    stop_reason="cancelled by user",
                    nit=steps,
                    n_evals=state.n_evals,
                    status=-4,
                )
                for observer in observers or []:
                    with contextlib.suppress(Exception):
                        observer.on_end(state, result)
            success = getattr(result, "success", None)
            message = str(getattr(result, "message", ""))
            stop_reason = _dls_stop_reason(clock, result, cancel_token)
            iterations = int(result.nit)
            count = getattr(result, "n_evals", None)
            if isinstance(count, numbers.Integral) and not isinstance(
                count, (bool, np.bool_)
            ):
                evaluations = int(count)
        else:
            cls = LeastSquares if optimizer == "least_squares" else OptimizerGeneric
            result = cls(problem).optimize(**kwargs)
            success = getattr(result, "success", None)
            message = str(getattr(result, "message", ""))
        if optimizer == "dls":
            run_time_s = time.monotonic() - started
        # Read again, the start's merit can differ in its last digit and would
        # call the start worse than itself. A clipped variable has another x; an
        # index variable written back replaces its glass even at the same x.
        stood = unmoved or (
            optimizer == "dls"
            and iterations == 0
            and not any(var.type == "index" for var in problem.variables)
            and _stands_at_start(result, start_values)
        )
        # After a STOP with no step the start was put back, not landed on a bound.
        if optimizer == "dls" and not unmoved:
            reading = True
            _clamp_round_off(problem, getattr(result, "x", None))
        if stood:
            merit_after: float | None = merit_before
        else:
            reading = True
            merit_after = _scalar(problem.sum_squared())
    except Exception as exc:  # noqa: BLE001 - restore, never leave a half-changed lens
        # Only time the run here when minimize itself raised: when the later
        # sum_squared() does, run_time_s, stop_reason and iterations already
        # describe the completed run and must survive.
        if optimizer == "dls" and run_time_s is None:
            run_time_s = time.monotonic() - started
        note = _restore(problem, start_values, snapshots)
        if writing:
            what = f"stopped after step {writing}; writing its lens back"
        elif reading:
            what = "reading the merit after the run"
        else:
            what = "the optimizer"
        return OptimizeOutcome(
            "fail",
            f"{what} raised {type(exc).__name__}: {str(exc)[:120]}"
            + (f"; {note}" if note else "; restored"),
            merit_before,
            None,
            success,
            message,
            tuple(notes),
            stop_reason=stop_reason,
            budget_reached=bool(clock and clock.fired),
            iterations=iterations,
            run_time_s=run_time_s,
            restore_incomplete=bool(note),
            quality_before=quality_before,
            evaluations=evaluations,
        )

    quality_after = None
    if merit_after is not None and math.isfinite(merit_after):
        quality_after = quality_before if stood else _read_quality(quality)
    refusal: str | None = None
    if after_run is not None:
        try:
            refusal = after_run()
        except Exception as exc:  # noqa: BLE001 - a result that cannot be read
            refusal = (
                f"the result could not be read: {type(exc).__name__}: {str(exc)[:200]}"
            )

    def failed(
        verdict: Verdict, why: str, failed_checks: tuple[str, ...] = ()
    ) -> OptimizeOutcome:
        note = _restore(problem, start_values, snapshots)
        if note:
            verdict = "fail"
        return OptimizeOutcome(
            verdict,
            f"{why}; {note}" if note else f"{why}; restored",
            merit_before,
            merit_after,
            success,
            message,
            tuple(notes),
            stop_reason=stop_reason,
            budget_reached=bool(clock and clock.fired),
            iterations=iterations,
            run_time_s=run_time_s,
            restore_incomplete=bool(note),
            quality_before=quality_before,
            quality_after=quality_after,
            stopped_at_start=unmoved and not note,
            evaluations=evaluations,
            failed_checks=failed_checks,
        )

    if merit_after is None or not math.isfinite(merit_after):
        return failed(
            "fail", f"the merit after optimizing is not finite ({merit_after})"
        )
    if not merit_no_worse(merit_before, merit_after):
        return failed(
            "fail", f"the merit got worse ({merit_before:.6g} -> {merit_after:.6g})"
        )
    found: list[str] = []
    sizes: dict[int, float] | None = None
    if positions is None:
        report = verify_system(lens)
        if report.verdict != "pass":
            return failed(
                "refused" if report.verdict == "refused" else "fail",
                f"the optimized lens does not verify ({report.verdict}): {report.why}",
                tuple(c.name for c in report.checks if c.verdict == "fail"),
            )
        found.extend(report.warnings)
        sizes = dict(report.semi_diameters)
    else:
        beams = {name: trace_beams(view) for name, view in positions.items()}
        sizes = largest_semi_diameters(b.radii for b in beams.values() if b)
        for name, view in positions.items():
            report = verify_system(view, at_least=sizes, beams=beams[name])
            if report.verdict != "pass":
                return failed(
                    "refused" if report.verdict == "refused" else "fail",
                    f"position {name} does not verify ({report.verdict}): {report.why}",
                    tuple(c.name for c in report.checks if c.verdict == "fail"),
                )
            found.extend(f"{name}: {text}" for text in report.warnings)
    if refusal is not None:
        return failed("fail", refusal)
    notes.extend(found)
    return OptimizeOutcome(
        "pass",
        f"merit {merit_before:.6g} -> {merit_after:.6g}; the lens verifies",
        merit_before,
        merit_after,
        success,
        message,
        tuple(notes),
        stop_reason=stop_reason,
        budget_reached=bool(clock and clock.fired),
        iterations=iterations,
        run_time_s=run_time_s,
        quality_before=quality_before,
        quality_after=quality_after,
        sizes=None if sizes is None else MappingProxyType(sizes),
        stopped_at_start=unmoved,
        evaluations=evaluations,
    )
