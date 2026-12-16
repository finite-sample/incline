"""Pointwise slope inference under a bound on the rate of slope change."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

Vector = npt.NDArray[np.float64]


def _area(weights: Vector, gaps: Vector) -> float:
    """Integrate one side of the Peano kernel from the outside toward the target."""
    # Between knots the derivative of the kernel is a cumulative weight.
    # Starting at the outside avoids subtracting nearly equal tail sums.
    knots = np.concatenate(([0.0], np.cumsum(np.cumsum(weights) * gaps)))
    left, right = knots[:-1], knots[1:]
    heights = np.abs(left) + np.abs(right)
    crosses = np.signbit(left) != np.signbit(right)
    # Split a crossing trapezoid into two triangles at the interpolated zero.
    fraction = np.divide(
        np.abs(left), heights, out=np.zeros_like(left), where=heights > 0
    )
    factor = np.where(crosses, fraction**2 + (1 - fraction) ** 2, 1.0)
    return float(gaps @ (heights * factor) / 2)


def slope_bounds(x: Vector, operator: Vector, max_curvature: float) -> Vector:
    """Compute the sharp absolute slope bias at each observed time.

    Args:
        x: Increasing time grid.
        operator: Rows of fixed first-derivative weights.
        max_curvature: Lipschitz constant of the slope.

    Returns:
        Maximum absolute bias in slope units.

    Raises:
        ValueError: The weights fail to reproduce lines or the bound overflows.
    """
    # An unrestricted intercept or slope would otherwise allow unbounded bias.
    gaps = np.diff(x)
    bounds = np.empty_like(x, dtype=float)
    for i, w in enumerate(operator):
        if not (abs(w.sum()) * np.ptp(x) <= 1e-8 and abs(w @ (x - x[i]) - 1) <= 1e-8):
            raise ValueError("Slope weights must reproduce constants and lines")
        # The kernel jumps at the target. Integrating each side separately
        # avoids interpolating across that jump, including on irregular grids.
        bounds[i] = max_curvature * (
            _area(w[:i], gaps[:i]) + _area(w[i + 1 :][::-1], gaps[i:][::-1])
        )
    if not np.isfinite(bounds).all():
        raise ValueError("Bias bound overflowed. Rescale time or outcome units.")
    return bounds


def _critical(ratio: float, level: float) -> float:
    """Quantile of the absolute value of a shifted standard normal."""

    # Solve for the offset from the bias. Direct folded-normal inversion
    # loses precision when bias is thousands of standard errors.
    def excess(z: float) -> float:
        if level >= 0.5:
            return float(ndtr(-z) + ndtr(-z - 2 * ratio) - (1 - level))
        return float(level - (ndtr(z) - ndtr(-z - 2 * ratio)))

    if ratio == 0:
        return float(-ndtri((1 - level) / 2))
    # Forty standard deviations cover even the smallest representable
    # Gaussian tail. Solving for the offset keeps the bracket bounded.
    offset, _ = brentq(excess, -min(ratio, 40.0), 40.0, full_output=True)
    return ratio + float(offset)


def slope_interval(
    estimate: Vector, se: Vector, bounds: Vector, level: float
) -> tuple[Vector, Vector, Vector]:
    """Invert the worst-case Gaussian coverage probability at each point.

    Args:
        estimate: Original slope estimates.
        se: Standard errors of the fixed slope estimator.
        bounds: Absolute bias bounds.
        level: Requested two-sided coverage.

    Returns:
        Lower endpoints, upper endpoints and critical values. A zero or
        missing standard error leaves the corresponding interval unavailable.

    Raises:
        ValueError: A ratio is too large to represent.
    """
    critical = np.full_like(se, np.nan)
    usable = np.isfinite(se) & (se > 0)
    with np.errstate(over="ignore"):
        ratios = bounds[usable] / se[usable]
    if not np.isfinite(ratios).all():
        raise ValueError("Bias-to-error ratio exceeds floating-point range")
    critical[usable] = [_critical(float(r), level) for r in ratios]
    radius = critical * se
    return estimate - radius, estimate + radius, critical
