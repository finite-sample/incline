# Uncertainty

A trend estimate without a standard error is a number you cannot act on. The
interactive explorer below is the fastest way to see what incline's intervals do
and where they stop being trustworthy.

```{raw} html
:file: _static/explorer.html
```

## How a standard error gets computed

Which machinery applies is decided by what the smoother *is*, never by its name.

| Route | When | What you get |
|---|---|---|
| `operator` | The derivative is a fixed linear map of the data | The sampling variance `diag(L Σ Lᵀ)`, conditional on the fitted or supplied noise covariance — no asymptotics, no resampling |
| `native` | The smoother is a probability model (Gaussian process, state space) | Its own posterior variance, which it already knows |
| `bootstrap` | Everything else | A simulated sampling distribution |

Whether a smoother is linear is settled by probing it, not by assumption:

| Linear — exact variance | Nonlinear — bootstrapped |
|---|---|
| Savitzky-Golay | Smoothing spline with GCV (penalty chosen from the data) |
| Local polynomial | LOESS with `robust=True` *(the default)* |
| Smoothing spline at fixed `penalty` | L1 trend filter |
| LOESS with `robust=False` | |
| Naive differencing | |

The declaration is enforced. A smoother that claims to be linear has its operator
checked against its own output before any exact standard error is issued, so a
wrong claim raises rather than quietly producing wrong inference.

## Choosing what to report

With `estimate(LocalPolynomial(), df)`, the default is a 95% pointwise
interval for the slope of the smoothed mean series. Use `confidence_level=0.90`
for 90% or `simultaneous=True` for a band across the grid with a fixed linear
smoother. Use `noise="ar1"` if successive errors follow a first-order
autoregression. This changes the error model independently of the bias options.

Two optional strategies address different questions.

- `inference=BiasCorrected()` estimates smoothing bias from a less smoothed
  pilot and subtracts it from the estimate. Its standard error accounts
  for that subtraction. This requires a linear smoother with a smoothing
  scale. Use `BiasCorrected(pilot_scale=0.1)` to specify the pilot scale.
- `inference=BiasAware(max_curvature=...)` keeps the point estimate and
  allows for a specified amount of bias in the interval. See below.

Import the strategy from `incline`. Use only one per fit. Pilot correction
can also be used with `with_uncertainty=False` because it changes the slope.

## A curvature limit for the underlying slope

Suppose you measure support in percentage points each day. Setting
`max_curvature=0.3` means the daily slope can change by at most 0.3
percentage points per day over one day, or 0.15 over half a day.
This restriction applies throughout the observed time range, including
between observations. The units are outcome units per squared time unit.
Datetime axes use days. Changing a numeric axis from days to hours means
dividing the limit by 24 squared.

For a fixed local polynomial of degree at least one, the option changes
the interval for the first derivative. It leaves the fitted slope and
standard error unchanged. Here the noise standard deviation is known
because we generate the observations ourselves.

```python
import numpy as np
import pandas as pd
from incline import IID, BiasAware, LocalPolynomial, estimate

x = np.arange(21.0) - 10
rng = np.random.default_rng(739)
data = pd.DataFrame({"value": 0.15 * x * abs(x) + rng.normal(size=len(x))})
model = LocalPolynomial(degree=1, bandwidth=0.16, kernel="uniform")

for limit in (0.0, 0.1, 0.3, 0.6):
    fit = estimate(
        model,
        data,
        noise=IID(standard_deviation=1.0),
        inference=BiasAware(max_curvature=limit),
    )
    print(limit, fit.bias_bound[10], fit.ci_lower[10], fit.ci_upper[10])
```

The slope at the midpoint is zero. The seven observations in the local
window have slope weights equal to their offsets divided by 28.
In this example the slope changes at the maximum allowed rate on both
sides. The expected fitted slope is 0.386 and its standard error is 0.189.
The table uses 30,000 independent Gaussian noise draws at this point
with seed 739, as in `tests/test_curvature.py`.

| Assumed limit | Maximum bias allowed | Interval width | Fraction covering zero |
|---:|---:|---:|---:|
| 0 | 0.000 | 0.741 | 46.3% |
| 0.1 | 0.129 | 0.884 | 61.6% |
| 0.3 | 0.386 | 1.393 | 95.1% |
| 0.6 | 0.771 | 2.165 | 100.0% (rounded) |

Choose a defensible limit before examining results. Reporting a range of
assumptions can be useful. Selecting the narrowest interval that supports
a conclusion invalidates the coverage argument.

### When coverage applies

For each preselected time, the interval covers the underlying slope at
least at the requested rate under these conditions.

- The time grid, kernel, degree, bandwidth and curvature limit are fixed
  independently of the observed outcomes.
- The slope satisfies the stated rate-of-change limit.
- The errors are jointly Gaussian with mean zero and the supplied
  covariance is correct. Use `Given` for a known full covariance matrix.

If any covariance parameters are estimated, including with the default
noise model, coverage is approximate. Supplying an estimate yourself also
does not make it known. Zero standard errors yield unavailable intervals.
The guarantee applies to individual times. It does not cover the whole
curve simultaneously, a selected maximum or a subsequent ranking.

### Calculation and diagnostics

For weights w at time t, the response to a bend at u equals the weighted
sum of max(time − u, 0) minus the indicator that u is below t. The
integral of its absolute value times the curvature limit gives the sharp
bias bound. The calculation splits the integral at the target and at
each sign change, including at boundaries and on irregular grids.

Following [Armstrong and Kolesár](https://doi.org/10.3982/QE1199),
the critical value is the requested quantile of the absolute value of a
unit-variance normal variable whose mean equals the bias bound divided by
the standard error. The interval extends that many standard errors on
each side of the original slope. A zero limit recovers the ordinary
normal interval.

Inspect `fit.summary()`, `fit.bias_bound` and `fit.critical_value`.
The DataFrame adds `bias_bound`, `critical_value`, `max_curvature` and
`covariance_source`. The interval method is `bias_aware`. The option
requires pointwise intervals and excludes pilot correction.

## Robust LOESS intervals

For `loess_trend(...)` with the default
`robust=True`, the bootstrap estimates the standard error. The pointwise
interval extends a normal critical value times that standard error on each
side of the original estimate. At 95% the multiplier is about 1.96.
This approximation assumes a roughly normal sampling distribution and
a reliable standard error. It can miss more often than the requested level.

Why center on the original estimate? Each bootstrap refit smooths an
already smoothed signal. On a bend, this second pass can shift the entire
distribution of refitted slopes. Taking percentiles of those slopes can
put both bounds far from the intended target.

In `tests/test_loess_coverage.py`, each series has 50 observations with
independent standard Gaussian noise. We evaluate the slope at position
25 (counting from zero), using a span of 0.3 and 100 bootstrap refits.
Let x be the position relative to that point. The deep test uses 400
series per signal and estimates the expected wave slope separately from
4,000 independent point fits.

| Signal | Underlying slope | Mean slope target | Hits for mean target | Hits for underlying slope |
|---|---:|---:|---:|---:|
| Line, 0.2x | 0.200 | 0.200 | 367/400 | 367/400 |
| Wave, 2 sin(πx/8) | 0.785 | about 0.389 | 371/400 | 1/400 |

The wave changes quickly relative to the smoothing window. Centering fixes
the extra shift from refitting. The initial smoothing bias remains. Check
whether the estimated slope changes materially over plausible spans before
interpreting a significance flag. These pointwise results do not establish
coverage after selecting a span from the data.

## Two things a standard error does not tell you

**It is about the smooth, not the truth.** Every smoother estimates the derivative
of its own smoothed curve. The gap between that and the true derivative is
smoothing bias, and it is governed by the bandwidth you chose. Measured over 120
replicates on a known trend:

| Method | reported SE ÷ actual spread | coverage of its own estimand | coverage of the *true* derivative |
|---|---|---|---|
| Savitzky-Golay, window 21 | 1.010 | 0.950 | 0.950 |
| Naive differencing | 1.001 | 0.949 | 0.949 |
| Local polynomial, bw 0.15 | 1.008 | 0.947 | **0.043** |
| Smoothing spline, λ=5·10⁴ | 1.018 | 0.952 | **0.056** |
| LOESS, span 0.3, `robust=False` | 1.026 | 0.952 | **0.089** |

The variance is right in every row. The last column collapses only where the
bandwidth oversmooths — the interval is correctly sized and centered in the wrong
place. `inference=BiasCorrected()` re-centers it, at roughly five times the width; on the
LOESS row that moves coverage from 0.089 to 0.941.

**It assumes independent noise unless told otherwise.** Under AR(1) errors with
φ=0.7 the independence assumption reports standard errors **29% of their true
size**. Pass `noise='ar1'`:

```python
from incline import sgolay_trend

result = sgolay_trend(df, noise="ar1")
```

`noise` is an estimation option, not a label. Without
`with_uncertainty=True`, it is accepted only by an adaptive smoothing spline,
where covariance changes penalty selection and the fitted curve. Fixed
smoothers reject it because it cannot affect their point estimate. Gaussian
process and state-space smoothers model noise internally and reject the
external option in both modes.

The autocorrelation is estimated from second differences of the raw series, never
from the smoother's residuals — smoothing strips the low-frequency noise along
with the trend, and residual-based estimates of φ come out around 0.21 when the
truth is 0.7.

For a nonlinear smoother, `Given(covariance)` uses a Gaussian parametric
bootstrap: each replicate draws an error vector from the complete supplied
covariance and refits the smoother. This preserves arbitrary off-diagonal
dependence that residual or block resampling cannot reconstruct from one
series. Supplying a covariance does not specify higher moments, so Gaussian
errors are the explicit distributional assumption on this route.

For an adaptive smoothing spline, the fitted covariance also enters the point
fit: the roughness penalty is selected by covariance-aware generalized maximum
likelihood and the curve is fit by penalized generalized least squares. Its
bootstrap draws Gaussian errors from that covariance and repeats covariance and
penalty estimation in every replicate. This follows the correlated-spline
framework of [Diggle and Hutchinson (1989)](https://research.lstmed.ac.uk/en/publications/on-spline-smoothing-with-autocorrelated-errors-2/)
and [Wang (1998)](https://www.semanticscholar.org/paper/35dcd8d5289206ee5488bfd29feaac9c68569140).

The GML fit reports `generalized_penalty` in its provenance and output frame.
It is the coefficient on roughness in the covariance-weighted objective
$ (y-f)^T \Sigma^{-1}(y-f) + \lambda f^T Kf $. Its scale therefore depends on
the fitted covariance. It is a diagnostic, not a value to pass back through the
public `penalty` argument, which configures SciPy's independent-error spline.

## Pointwise versus whole-curve

A 95% pointwise interval fails somewhere along a 130-point curve far more often
than 5% of the time. For fixed linear smoothers, `simultaneous=True` widens to
a band that covers the whole curve at once — for the explorer's default series
that multiplier is 3.46 rather than 1.96. Bootstrap and native-posterior
smoothers reject this option because they do not provide a validated
whole-curve band.

## Reading an inference report

`estimate(smoother, df)` returns a structured fit.
Use `fit.summary()` for a readable report or `fit.inference` for its fields.
`status` is `partial` if only some rows have usable intervals. A row
with a zero standard error has no zero-exclusion decision, even when
the caller supplied a zero noise scale. The numerical bounds remain
available. The report distinguishes supplied and estimated scales.

For example, a robust LOESS fit can have `uncertainty_method="bootstrap"`
and `interval_method="normal"`. The first describes how the spread was
estimated. The second describes the calculation of the endpoints.
The diagnostics distinguish requested, attempted, successful and failed
refits. A warning about a failed draw means fewer draws contributed.
When every refit fails, the call raises an exception.

Supply `confidence_level` only when requesting an interval. Use
`n_bootstrap` only for a bootstrap, and `random_state` only for
resampling or simulated bands. A bootstrap uses 200 draws by default
and the seasonal pipeline uses 100. A linear smoother can apply pilot
bias correction even when you only request a point estimate.

Ranking constructs a new normal interval for supported aggregates.
`uncertainty_exact` describes propagation of the standard error, with
no guarantee about coverage after ranking. In a SiZer sweep,
`available` marks usable cells and the tabular sign is missing elsewhere.
A simultaneous band applies within one scale.

## The columns

Every estimator returns the same schema, whether or not it can support a standard
error:

```
derivative_value      the point estimate
derivative_standard_error         NaN when unavailable
derivative_ci_lower   NaN when derivative_standard_error is NaN
derivative_ci_upper
uncertainty_method             'operator' | 'native' | 'bootstrap' | None
confidence_level                interval level, or NaN
simultaneous                    whether this is a whole-curve band
bias_corrected                  whether pilot-fit correction was applied
excludes_zero       nullable Boolean
interval_status     available, unavailable or not_requested
interval_reason     reason for an unavailable interval
interval_method     bias_aware, normal, simulated_band, posterior, percentile or None
```

`derivative_standard_error` of NaN with `uncertainty_method` of None is a deliberate, documented state.
It is never a missing column, so downstream code can always index it.

Pass `with_uncertainty=False` to skip uncertainty calculations and any bootstrap refits.
