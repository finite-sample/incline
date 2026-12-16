"""Separate interval calibration from smoothing bias at a fixed time."""

import numpy as np
import pytest

from incline.axis import TimeAxis
from incline.smoothers import Loess
from tests._statistics import (
    DEEP_REPS,
    FAST_REPS,
    assert_proportion,
    coverage_at,
    monte_carlo,
)

AXIS = TimeAxis.positional(50)
POINT = 25
X = AXIS.x - AXIS.x[POINT]


@pytest.mark.parametrize(
    "reps", [FAST_REPS, pytest.param(DEEP_REPS, marks=pytest.mark.slow)]
)
@pytest.mark.parametrize("shape", ["line", "wave"])
def test_robust_loess_intervals(shape, reps, capsys):
    smoother = Loess()
    if shape == "line":
        signal, derivative = 0.2 * X, np.full_like(X, 0.2)
        # Symmetric errors and equivariance to adding a line give this exactly.
        target = 0.2
    else:
        signal = 2 * np.sin(np.pi * X / 8)
        derivative = np.pi / 4 * np.cos(np.pi * X / 8)
        # Use independent point fits. Reusing the interval study to estimate
        # its own target would hide a systematic centering error.
        reference = np.random.default_rng(97251)
        target = float(
            np.mean(
                [
                    smoother.evaluate(
                        AXIS, signal + reference.normal(size=AXIS.n), 1
                    ).derivative[POINT]
                    for _ in range(10 * reps)
                ]
            )
        )

    result = monte_carlo(
        smoother,
        AXIS,
        signal,
        derivative,
        POINT,
        reps,
        sigma=1.0,
        seed=1079,
        n_bootstrap=100,
    )
    expected_rate = coverage_at(result, target)
    truth_rate = coverage_at(result, derivative[POINT])
    with capsys.disabled():
        print(
            f"  robust LOESS {shape} n={reps} target={target:.4f} "
            f"coverage={expected_rate:.3f} truth={truth_rate:.3f} "
            f"SE/SD={result.se_ratio:.3f}"
        )
    assert_proportion(expected_rate, reps, 0.95, shape)
    if shape == "wave":
        # Negative control: the signal bends too quickly for this span.
        assert truth_rate < 0.05


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("explicit", [True, False])
def test_loess_bootstrap_centers_on_reported_fit(order, explicit):
    """Exercise both bootstrap engines and a nondefault confidence level."""
    from statistics import NormalDist

    import pandas as pd

    from incline import loess_trend
    from incline.noise import Given

    signal = 2 * np.sin(np.pi * X / 8)
    frame = pd.DataFrame(
        {"value": signal + np.random.default_rng(41).normal(size=AXIS.n)}
    )
    noise = Given(np.eye(AXIS.n)) if explicit else None
    fit = loess_trend(
        frame,
        noise=noise,
        derivative_order=order,
        with_uncertainty=True,
        n_bootstrap=40,
        confidence_level=0.9,
        random_state=71,
    )
    original = loess_trend(frame, derivative_order=order)
    np.testing.assert_array_equal(fit.derivative_value, original.derivative_value)
    assert (fit.derivative_standard_error > 0).all()
    radius = NormalDist().inv_cdf(0.95) * fit.derivative_standard_error
    np.testing.assert_allclose(fit.derivative_ci_lower, fit.derivative_value - radius)
    np.testing.assert_allclose(fit.derivative_ci_upper, fit.derivative_value + radius)
    np.testing.assert_array_equal(
        fit.significant_trend, fit.derivative_value.abs() > radius
    )
