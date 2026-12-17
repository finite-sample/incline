# incline: Estimate Local Trend in a Noisy Time Series

[![PyPI version](https://img.shields.io/pypi/v/incline.svg)](https://pypi.org/project/incline/)
[![Downloads](https://static.pepy.tech/badge/incline)](https://pepy.tech/project/incline)
[![CI](https://github.com/finite-sample/incline/actions/workflows/ci.yml/badge.svg)](https://github.com/finite-sample/incline/actions?query=workflow%3Aci)
[![Docs](https://img.shields.io/badge/docs-github.io-blue)](https://finite-sample.github.io/incline/)

How fast is a noisy series rising or falling? Estimate the local slope
and a 95% interval at each observation.

```python
import numpy as np
import pandas as pd
from incline import LocalPolynomial, estimate

rng = np.random.default_rng(42)
df = pd.DataFrame(
    {"value": np.linspace(0, 10, 100) + rng.normal(0, 0.5, 100)},
    index=pd.date_range("2020-01-01", periods=100),
)

fit = estimate(LocalPolynomial(), df)
print(fit.summary())
print(fit.derivative[-1], fit.ci_lower[-1], fit.ci_upper[-1])
```

On the last day the smoothed slope is **0.078 units per day** with an
approximate 95% interval of **[0.052, 0.103]**. The default quadratic fit
uses a Gaussian kernel with bandwidth 20% of the time span. The interval
assumes independent errors with a common variance estimated from the data.
The estimated noise standard deviation is 0.3675 in this sample,
compared with 0.5 in the data generator. The interval applies to one
preselected time. A sharp turn can make the instantaneous
slope quite different from the smoothed slope.

| To change | Use |
|---|---|
| Smoothing scale | `estimate(LocalPolynomial(bandwidth=0.1), df)` |
| Error model for serial correlation | `estimate(LocalPolynomial(), df, noise="ar1")` |
| Confidence level | `estimate(LocalPolynomial(), df, confidence_level=0.90)` |
| Compute only the slope and fitted series | `estimate(LocalPolynomial(), df, with_uncertainty=False)` |

For a DataFrame, use `fit.to_frame(df)` or `from incline import estimate_trend`
and call `estimate_trend(df)`. The `excludes_zero` column is missing when
the interval is unavailable. Check `interval_reason` before interpreting it.

Intervals can be expensive. Robust LOESS, adaptive smoothing splines and
L1 trend filtering use 200 bootstrap refits by default. Set `random_state` for reproducibility
on those fits. See the [inference guide](https://finite-sample.github.io/incline/uncertainty.html)
for advanced bias options and simultaneous bands.

## How uncertainty is computed

| Route | When it applies | What you get |
|---|---|---|
| `operator` | The derivative is a fixed linear map of the data | The sampling variance conditional on the fitted or supplied noise covariance — no asymptotics, no resampling |
| `native` | The smoother is a probability model (Gaussian process, state space) | Its own posterior variance |
| `bootstrap` | Everything else | A simulated sampling distribution |

Which case a smoother falls into is settled by probing it, not by assumption:

| Linear — exact variance | Nonlinear — bootstrapped |
|---|---|
| Savitzky-Golay | Smoothing spline with GCV |
| Local polynomial | LOESS with `robust=True` *(the default)* |
| Smoothing spline at fixed `λ` | L1 trend filter |
| LOESS with `robust=False` | |
| Naive differencing | |

A smoother that claims to be linear has its operator checked against its own
output before any exact standard error is issued, so a wrong claim raises rather
than quietly producing wrong inference.

## Do the standard errors work?

Measured, not asserted. `tests/test_econometrics.py` simulates from known truth
and checks the classic properties — unbiasedness, coverage, size and power. Over
400 replicates, with the truth inside each estimator's approximation space so
that smoothing bias is exactly zero:

| estimator | bias (t) | reported SE ÷ actual spread | coverage of a nominal 95% interval |
|---|---|---|---|
| local polynomial, degree 2 | −2.18 | 0.997 | 0.943 |
| Savitzky-Golay, degree 3 | −0.53 | 0.958 | 0.945 |
| naive differencing | −0.98 | 0.974 | 0.953 |
| LOESS (`robust=False`) | −1.29 | 0.975 | 0.932 |
| smoothing spline | −1.24 | 0.953 | 0.920 |

Every result passes the predeclared, replicate-count-aware `simcheck` gate:
absolute bias stays within three Monte Carlo standard errors and coverage stays
inside the binomial band for 0.95. Under the null the significance flag fires
4.8–8.0% of the time against a nominal 5%; for slopes of 0, 0.02, 0.05 and 0.20,
the Savitzky-Golay test rejects 6.0%, 21.0%, 79.2% and 100% of the time.

## What the intervals do not tell you

A smoother can flatten a sharp change in slope. The interval describes
sampling uncertainty around the slope the smoother estimates on average.
Smoothing bias can put the underlying slope well outside the interval.
Pilot bias correction can widen intervals substantially.

**Robust LOESS** (the default for `loess_trend`) uses an approximate normal
interval centered on the reported estimate with a bootstrap standard error.
In a [400-series study](https://github.com/finite-sample/incline/blob/0d4d3b37741f44a180a456318d0b61ff8e4a1c3f/tests/test_loess_coverage.py), nominal 95% intervals
covered the expected slope estimate 367 times on a line and 371 times on a
wave at the midpoint, about 92% in both cases. Only one wave interval covered the underlying slope.
See [uncertainty](https://finite-sample.github.io/incline/uncertainty.html#robust-loess-intervals) for the assumptions and example.

The default also assumes **independent** noise. Under AR(1) errors with φ=0.7
that reports standard errors about a quarter of their true size and covers 39%
of the time; `noise="ar1"` recovers most of it. See
[Limitations](https://finite-sample.github.io/incline/limitations.html) for both
in full, with numbers.

For local polynomial slopes, a curvature limit can widen pointwise intervals to
account for possible smoothing bias. It bounds how quickly the underlying
slope can change. The [curvature example](https://finite-sample.github.io/incline/uncertainty.html#a-curvature-limit-for-the-underlying-slope)
shows how coverage changes when the assumed limit is too small.

## Methods

```python
from incline import (
    naive_trend,  # central differences; the baseline to beat
    sgolay_trend,  # local polynomial on a fixed window
    local_polynomial_trend,  # kernel-weighted local regression
    loess_trend,  # LOESS
    smoothing_spline_trend,  # cubic smoothing spline
    l1_trend_filter,  # piecewise-polynomial with sparse kinks
    gp_trend,  # Gaussian process derivative posterior
    kalman_trend,  # local linear trend state-space model
)
```

Plus `SiZer` for multi-scale analysis, `deseasonalize` for seasonal adjustment,
and `trending` for ranking thousands of series by how fast they are moving. It
propagates uncertainty for supported summaries so the ranking can say which
leaders are distinguishable from flat.

## Installation

You need Python 3.13 or later. Upgrading from 2.x? The DataFrame shortcut
now fits a local polynomial and computes intervals. For the previous
behavior, use `estimate_trend(df, method="smoothing_spline", with_uncertainty=False)`.
See the [migration table](https://github.com/finite-sample/incline/blob/master/CHANGELOG.md)
for renamed fields and inference settings.

```bash
pip install incline
```

## Documentation

[finite-sample.github.io/incline](https://finite-sample.github.io/incline/) —
including an [interactive
explorer](https://finite-sample.github.io/incline/uncertainty.html) where you
can move the smoothing slider and watch the interval trade width for bias.

For background on what "the trend over a window" even means, see
[this note](https://web.archive.org/web/20250124032918/http://gbytes.gsood.com/2018/06/22/talking-on-a-tangent/).

## Authors

Gaurav Sood and contributors.

## License

MIT
