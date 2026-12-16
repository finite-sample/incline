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
