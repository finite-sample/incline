"""Structured trend estimates and their pandas representation.

:class:`TrendEstimate` keeps point estimates, uncertainty, provenance, and the
original index together. :meth:`TrendEstimate.to_frame` derives the stable
tabular schema used by the convenience API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from .uncertainty import normal_interval

if TYPE_CHECKING:
    from .axis import TimeAxis

# Columns every estimate produces, in the derivative_order they appear in the frame.
CORE_COLUMNS = (
    "smoothed_value",
    "derivative_value",
    "derivative_method",
    "derivative_order",
    "derivative_standard_error",
    "derivative_ci_lower",
    "derivative_ci_upper",
    "uncertainty_method",
    "confidence_level",
    "simultaneous",
    "bias_corrected",
    "noise_model",
    "excludes_zero",
    "interval_status",
    "interval_method",
    "interval_reason",
)


@dataclass(frozen=True)
class Provenance:
    """How an estimate was produced.

    Recorded so that a result can be interpreted without reconstructing the
    call that made it -- particularly which uncertainty strategy ran, since
    that determines what the interval means.

    Attributes:
        method: Smoother name, e.g. ``'sgolay'``.
        uncertainty_method: How uncertainty was obtained: ``'operator'``,
            ``'bootstrap'``, ``'native'``, or None when no standard error
            was computed.
        noise: Description of the noise model.
        bias_corrected: Whether a pilot-fit bias correction was applied.
        simultaneous: Whether the interval is a simultaneous band rather than
            a pointwise interval.
        params: Smoother-specific settings, emitted as extra frame columns.
        interval_method: Rule used to construct interval endpoints.
        requested_level: Probability requested even when refits are unavailable.
        diagnostics: Effective options, draw counts and failure details.
    """

    method: str
    uncertainty_method: str | None = None
    noise: str | None = None
    bias_corrected: bool = False
    simultaneous: bool = False
    params: dict[str, Any] = field(default_factory=dict)
    interval_method: str | None = None
    requested_level: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InferenceReport:
    """Fit-level interval interpretation, separate from pointwise availability."""

    status: str
    uncertainty_method: str | None
    noise: str | None
    target: str
    interval_method: str | None
    scope: str | None
    confidence_level: float | None
    diagnostics: dict[str, Any]
    reason: str | None
    assumptions: str


def interval_decisions(
    lower: npt.NDArray[np.float64],
    upper: npt.NDArray[np.float64],
    error: npt.NDArray[np.float64],
) -> pd.arrays.BooleanArray:
    """Identify usable intervals excluding zero.

    Args:
        lower: Lower endpoints.
        upper: Upper endpoints.
        error: Standard errors.

    Returns:
        Nullable flags. Zero spread is treated as degenerate even when supplied.
    """
    usable = np.isfinite(lower) & np.isfinite(upper) & np.isfinite(error) & (error > 0)
    return pd.arrays.BooleanArray((lower > 0) | (upper < 0), ~usable)


@dataclass(frozen=True)
class TrendEstimate:
    """A smoothed series and the derivative of that smooth, with uncertainty.

    Attributes:
        axis: The time axis the estimate lives on.
        values: The smoothed series.
        derivative: The derivative of the smooth, per unit of ``axis.x``.
        derivative_order: Which derivative ``derivative`` holds.
        provenance: How the estimate was produced.
        standard_error: Standard error of ``derivative``, or None when unavailable.
        ci_lower: Lower interval bound, or None.
        ci_upper: Upper interval bound, or None.
        confidence_level: Confidence level of the interval, or None when no
            interval exists.
        bias_bound: Worst-case slope bias under the supplied curvature limit.
        critical_value: Pointwise multiplier for a bias-aware interval.
        index: Original pandas index, preserved for ``to_frame``.
    """

    axis: TimeAxis
    values: npt.NDArray[np.float64]
    derivative: npt.NDArray[np.float64]
    derivative_order: int
    provenance: Provenance
    standard_error: npt.NDArray[np.float64] | None = None
    ci_lower: npt.NDArray[np.float64] | None = None
    ci_upper: npt.NDArray[np.float64] | None = None
    confidence_level: float | None = None
    index: pd.Index | None = None
    bias_bound: npt.NDArray[np.float64] | None = None
    critical_value: npt.NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        """Validate result shapes, intervals, and uncertainty metadata."""
        n = self.axis.n
        for name in (
            "values",
            "derivative",
            "standard_error",
            "ci_lower",
            "ci_upper",
            "bias_bound",
            "critical_value",
        ):
            arr = getattr(self, name)
            if arr is None:
                continue
            array = np.asarray(arr, dtype=np.float64)
            if array.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional")
            if len(array) != n:
                raise ValueError(
                    f"{name} has length {len(array)} but the axis has {n} points"
                )
            object.__setattr__(self, name, array)
        has_bounds = self.bias_bound is not None or self.critical_value is not None
        if (has_bounds or self.provenance.interval_method == "bias_aware") and (
            self.bias_bound is None
            or self.critical_value is None
            or self.provenance.interval_method != "bias_aware"
            or not {"covariance", "max_curvature"} <= self.provenance.diagnostics.keys()
            or not np.all(np.isfinite(self.bias_bound) & (self.bias_bound >= 0))
            or np.any(self.critical_value < 0)
            or np.any(np.isinf(self.critical_value))
        ):
            raise ValueError("Invalid bias-aware interval diagnostics")
        if (
            isinstance(self.derivative_order, (bool, np.bool_))
            or not isinstance(self.derivative_order, (int, np.integer))
            or self.derivative_order < 0
        ):
            raise ValueError("derivative_order must be a nonnegative integer")
        if self.standard_error is not None and (
            np.any(np.isinf(self.standard_error))
            or np.any(self.standard_error[np.isfinite(self.standard_error)] < 0)
        ):
            raise ValueError("standard_error must be nonnegative and not infinite")
        if (self.ci_lower is None) != (self.ci_upper is None):
            raise ValueError("ci_lower and ci_upper must be supplied together")
        if (
            self.ci_lower is not None
            and self.ci_upper is not None
            and np.any(self.ci_lower > self.ci_upper)
        ):
            raise ValueError("ci_lower cannot exceed ci_upper")
        has_interval = self.ci_lower is not None
        if self.confidence_level is None:
            if has_interval:
                raise ValueError("an interval requires confidence_level")
        elif (
            isinstance(self.confidence_level, (bool, np.bool_))
            or not isinstance(
                self.confidence_level, (int, float, np.integer, np.floating)
            )
            or not np.isfinite(self.confidence_level)
            or not 0.0 < self.confidence_level < 1.0
        ):
            raise ValueError(
                "confidence_level must be finite and strictly between 0 and 1"
            )
        elif not has_interval:
            raise ValueError("confidence_level requires interval bounds")
        if self.index is not None and len(self.index) != n:
            raise ValueError(
                f"index has length {len(self.index)} but the axis has {n} points"
            )

    @property
    def has_uncertainty(self) -> bool:
        """Whether this estimate carries a standard error."""
        return self.standard_error is not None

    @property
    def excludes_zero(self) -> pd.arrays.BooleanArray:
        """Whether each usable interval excludes zero, missing otherwise."""
        if (
            self.ci_lower is None
            or self.ci_upper is None
            or self.standard_error is None
        ):
            return pd.arrays.BooleanArray(
                np.zeros(self.axis.n, dtype=bool), np.ones(self.axis.n, dtype=bool)
            )
        return interval_decisions(self.ci_lower, self.ci_upper, self.standard_error)

    @property
    def interval_status(self) -> npt.NDArray[np.str_]:
        """Distinguish missing requests from unavailable or degenerate rows."""
        if self.ci_lower is None:
            requested = (
                self.provenance.requested_level is not None or self.has_uncertainty
            )
            return np.full(self.axis.n, "unavailable" if requested else "not_requested")
        return np.where(self.excludes_zero.isna(), "unavailable", "available")

    @property
    def inference(self) -> InferenceReport:
        """Describe what actually ran, including unsuccessful requests."""
        p = self.provenance
        states = np.unique(self.interval_status)
        status = str(states[0]) if len(states) == 1 else "partial"
        reason = p.diagnostics.get("reason")
        if status in ("unavailable", "partial") and reason is None:
            reason = "missing bounds or nonpositive standard error"
        level = self.confidence_level or p.requested_level
        method = p.interval_method
        scope = (
            None
            if level is None
            else ("simultaneous" if p.simultaneous else "pointwise")
        )
        quantity = (
            "level"
            if self.derivative_order == 0
            else f"slope per {'day' if self.axis.unit == 'days' else 'index unit'}"
            if self.derivative_order == 1
            else f"derivative of order {self.derivative_order} ({self.axis.unit})"
        )
        if method == "bias_aware":
            target = f"underlying {quantity}"
            assumptions = (
                "Pointwise Gaussian coverage requires fixed weights, a valid "
                "curvature bound and the correct noise covariance."
            )
            if p.diagnostics["covariance"] == "estimated":
                assumptions += " Estimated covariance makes coverage approximate."
        elif p.uncertainty_method == "native":
            target = f"posterior {quantity}"
            assumptions = "Conditional on the fitted probability model."
        elif p.uncertainty_method == "pipeline_bootstrap":
            target = f"seasonally adjusted {quantity}"
            assumptions = "Approximate. Each draw repeats decomposition and estimation."
        elif p.uncertainty_method == "operator":
            target = f"{quantity} of the smoothed mean series"
            assumptions = (
                "Assumes the specified noise model. Smoothing bias can remain."
            )
        else:
            target = f"expected fitted {quantity}"
            assumptions = "Approximate. Smoothing bias can remain."
        if level is None:
            assumptions = "No interval requested."
            target = f"fitted {quantity}"
        elif status == "unavailable":
            assumptions = "No usable interval. Zero exclusion is unknown."
        elif method == "normal":
            assumptions += " Assumes approximately normal sampling errors."
        return InferenceReport(
            status,
            p.uncertainty_method,
            p.noise,
            target,
            method,
            scope,
            level,
            dict(p.diagnostics),
            reason,
            assumptions,
        )

    def summary(self) -> str:
        """Render a compact report from the recorded method and results."""
        info = self.inference
        p = self.provenance
        rows = [
            f"{p.method} ({self.axis.n} observations)",
            info.target,
            f"Interval  {info.status}",
        ]
        if info.confidence_level is not None:
            rows.append(f"Requested  {info.confidence_level:.2%} {info.scope}")
            if p.uncertainty_method:
                rows.append(f"Method  {p.uncertainty_method} ({info.interval_method})")
        if info.reason:
            rows.append(info.reason)
        if p.noise:
            rows.append(p.noise)
        if p.bias_corrected:
            rows.append("Pilot bias correction applied")
        details = {**p.params, **info.diagnostics}
        if "requested" in details:
            details["bootstrap draws requested"] = details.pop("requested")
        rows.extend(
            f"{k.replace('_', ' ').capitalize()}  {v}"
            for k, v in details.items()
            if k != "reason"
        )
        return "\n".join([*rows, info.assumptions])

    def to_frame(self, source: pd.DataFrame | None = None) -> pd.DataFrame:
        """Render the estimate as a DataFrame.

        Args:
            source: The original input frame. When given, its columns are
                preserved and the estimate's columns appended.

        Returns:
            A frame carrying every column in :data:`CORE_COLUMNS`, plus the
            smoother's own parameters.

        Raises:
            ValueError: If a smoother parameter uses the name of a core result
                column.
        """
        nan = np.full(self.axis.n, np.nan)
        columns: dict[str, Any] = {
            "smoothed_value": self.values,
            "derivative_value": self.derivative,
            "derivative_method": self.provenance.method,
            "derivative_order": self.derivative_order,
            "derivative_standard_error": self.standard_error
            if self.standard_error is not None
            else nan,
            "derivative_ci_lower": (
                self.ci_lower if self.ci_lower is not None else nan
            ),
            "derivative_ci_upper": (
                self.ci_upper if self.ci_upper is not None else nan
            ),
            "uncertainty_method": self.provenance.uncertainty_method,
            "confidence_level": (
                self.confidence_level if self.confidence_level is not None else np.nan
            ),
            "simultaneous": self.provenance.simultaneous,
            "bias_corrected": self.provenance.bias_corrected,
            "noise_model": self.provenance.noise,
            "excludes_zero": self.excludes_zero,
            "interval_status": self.interval_status,
            "interval_method": self.provenance.interval_method,
            "interval_reason": np.where(
                self.interval_status == "unavailable",
                np.asarray(self.inference.reason, dtype=object),
                np.asarray(None, dtype=object),
            ),
        }
        if self.bias_bound is not None:
            columns.update(
                bias_bound=self.bias_bound,
                critical_value=self.critical_value,
                max_curvature=self.provenance.diagnostics["max_curvature"],
                covariance_source=self.provenance.diagnostics["covariance"],
            )
        collisions = set(columns).intersection(self.provenance.params)
        if collisions:
            names = ", ".join(sorted(collisions))
            raise ValueError(
                f"provenance params cannot overwrite core columns: {names}"
            )
        columns.update(self.provenance.params)

        if source is not None:
            odf = source.copy()
            for name, value in columns.items():
                odf[name] = value
            return odf

        return pd.DataFrame(
            columns,
            index=self.index if self.index is not None else pd.RangeIndex(self.axis.n),
        )

    def with_uncertainty(
        self,
        standard_error: npt.NDArray[np.float64] | None,
        uncertainty_method: str | None,
        ci_lower: npt.NDArray[np.float64] | None = None,
        ci_upper: npt.NDArray[np.float64] | None = None,
        confidence_level: float = 0.95,
        noise: str | None = None,
        simultaneous: bool = False,
    ) -> TrendEstimate:
        """Return a copy carrying uncertainty.

        When ``ci_lower``/``ci_upper`` are omitted a normal-theory interval is
        built from ``standard_error``. Bootstrap percentile intervals are not symmetric
        about the point estimate, so those are passed explicitly.

        Args:
            standard_error: Standard errors, or None.
            uncertainty_method: Label recorded in provenance.
            ci_lower: Explicit lower bounds.
            ci_upper: Explicit upper bounds.
            confidence_level: Confidence level for a normal-theory interval.
            noise: Description of the noise model used.
            simultaneous: Whether the band is simultaneous.

        Returns:
            A new TrendEstimate.

        Raises:
            ValueError: If only one bound is supplied or a simultaneous band
                is requested without explicit bounds.
        """
        from dataclasses import replace

        if (ci_lower is None) != (ci_upper is None):
            raise ValueError("ci_lower and ci_upper must be supplied together")
        if simultaneous and ci_lower is None:
            raise ValueError("A simultaneous band requires explicit bounds")
        generated = ci_lower is None
        if standard_error is not None and generated:
            ci_lower, ci_upper = normal_interval(
                self.derivative, standard_error, confidence_level
            )

        provenance = self.provenance
        if provenance.interval_method == "bias_aware":
            diagnostics = dict(provenance.diagnostics)
            diagnostics.pop("max_curvature", None)
            diagnostics.pop("covariance", None)
            provenance = replace(
                provenance, interval_method=None, diagnostics=diagnostics
            )

        return replace(
            self,
            standard_error=standard_error,
            bias_bound=None,
            critical_value=None,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            confidence_level=confidence_level,
            provenance=replace(
                provenance,
                uncertainty_method=uncertainty_method,
                interval_method="normal"
                if generated and uncertainty_method != "native"
                else {
                    "operator": "simulated_band" if simultaneous else "normal",
                    "native": "posterior",
                    "pipeline_bootstrap": "percentile",
                }.get(uncertainty_method or "", provenance.interval_method),
                noise=noise,
                simultaneous=simultaneous,
            ),
        )
