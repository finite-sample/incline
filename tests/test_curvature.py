"""Bias-aware inference against exact slopes and worst-case curvature."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from incline import (
    IID,
    BiasAware,
    Given,
    LocalPolynomial,
    Loess,
    estimate,
    estimate_trend,
    local_polynomial_trend,
)

X = np.arange(21.0) - 10
DATA = pd.DataFrame({"value": np.sin(X)})
MODEL = LocalPolynomial(degree=1, bandwidth=0.16, kernel="uniform")
OPTIONS = {
    "with_uncertainty": True,
    "inference": BiasAware(max_curvature=0.3),
    "noise": IID(1.0),
}


def test_seven_point_slope_and_public_routes():
    # At the midpoint the least-squares weights are j / 28 for j=-3,...,3.
    fit = estimate(MODEL, DATA, **OPTIONS)
    assert fit.standard_error[10] == pytest.approx(1 / np.sqrt(28))
    assert fit.bias_bound[10] == pytest.approx(0.3 * 36 / 28)
    assert fit.inference.interval_method == "bias_aware"
    assert fit.inference.diagnostics["covariance"] == "supplied"
    assert "underlying slope" in fit.inference.target
    for call in (
        local_polynomial_trend,
        lambda df, **kw: estimate_trend(df, method="local_poly", **kw),
    ):
        result = call(DATA, degree=1, bandwidth=0.16, kernel="uniform", **OPTIONS)
        pd.testing.assert_frame_equal(result, fit.to_frame(DATA))


def test_coverage_at_worst_case_and_false_bound():
    # The slope at zero is zero. This curve saturates the bound on both sides.
    y = 0.3 * X * abs(X) / 2
    fit = estimate(MODEL, DATA.assign(value=y), **OPTIONS)
    assert fit.derivative[10] == pytest.approx(fit.bias_bound[10])
    rng = np.random.default_rng(739)
    errors = rng.normal(size=(30000, 7)) @ np.arange(-3, 4) / 28
    slopes = errors + fit.derivative[10]
    radius = fit.ci_upper[10] - fit.derivative[10]
    assert np.mean(abs(slopes) <= radius) == pytest.approx(0.95, abs=0.006)
    assert np.mean(abs(slopes) <= norm.ppf(0.975) / np.sqrt(28)) < 0.55
    wrong = estimate(
        MODEL,
        DATA.assign(value=y),
        **(OPTIONS | {"inference": BiasAware(max_curvature=0.1)}),
    )
    assert np.mean(abs(slopes) <= wrong.ci_upper[10] - wrong.derivative[10]) < 0.7


@pytest.mark.parametrize("value", [True, -1, np.inf, np.nan, "2"])
def test_invalid_curvature(value):
    with pytest.raises(ValueError, match="max_curvature"):
        estimate(
            MODEL, DATA, with_uncertainty=True, inference=BiasAware(max_curvature=value)
        )


@pytest.mark.parametrize(
    "options",
    [
        {"with_uncertainty": False},
        {"simultaneous": True},
        {"derivative_order": 0},
        {"derivative_order": 2},
    ],
)
def test_incompatible_requests(options):
    with pytest.raises(ValueError, match="max_curvature"):
        estimate(LocalPolynomial(), DATA, **(OPTIONS | options))


def test_unsupported_smoother():
    with pytest.raises(ValueError, match="max_curvature"):
        estimate(Loess(), DATA, **OPTIONS)


@pytest.mark.parametrize("kernel", ["gaussian", "epanechnikov", "uniform"])
def test_irregular_boundary_matches_independent_integral(kernel):
    # Directly integrate the response to a hinge at each possible knot.
    # The implementation instead accumulates weights from the outside in.
    from scipy.integrate import quad

    x = np.arange(12.0) ** 1.2
    frame = pd.DataFrame({"value": np.cos(x)}, index=x)
    cov = 0.6 ** np.abs(np.subtract.outer(np.arange(len(x)), np.arange(len(x))))
    model = LocalPolynomial(kernel=kernel, bandwidth=0.55)
    fit = estimate(
        model,
        frame,
        with_uncertainty=True,
        noise=Given(cov),
        inference=BiasAware(max_curvature=0.3),
        confidence_level=0.9,
    )
    for i in [0, 4, len(x) - 1]:
        w = np.array(
            [model.evaluate(fit.axis, e, 1).derivative[i] for e in np.eye(len(x))]
        )

        def kernel_size(u, weights=w, point=x[i]):
            return abs(weights @ np.maximum(x - u, 0.0) - float(u < point))

        area = quad(kernel_size, x[0], x[-1], points=x, limit=200, epsabs=1e-9)[0]
        assert fit.bias_bound[i] == pytest.approx(0.3 * area, rel=1e-7)
        se = np.sqrt(w @ cov @ w)
        assert fit.standard_error[i] == pytest.approx(se)
        c = fit.critical_value[i]
        ratio = 0.3 * area / se
        assert norm.cdf(c - ratio) - norm.cdf(-c - ratio) == pytest.approx(
            0.9, abs=1e-7
        )


def test_units_translation_and_reversal():
    days = estimate(MODEL, DATA, **OPTIONS)
    hours = estimate(
        MODEL,
        DATA.set_axis(24 * X + 1000),
        **(OPTIONS | {"inference": BiasAware(max_curvature=0.3 / 24**2)}),
    )
    reverse = estimate(MODEL, DATA.iloc[::-1].reset_index(drop=True), **OPTIONS)
    for name in ("derivative", "standard_error", "bias_bound", "ci_lower", "ci_upper"):
        np.testing.assert_allclose(
            getattr(hours, name) * 24, getattr(days, name), atol=1e-12
        )
    np.testing.assert_allclose(reverse.bias_bound[::-1], days.bias_bound)
    np.testing.assert_allclose(-reverse.ci_upper[::-1], days.ci_lower)
    np.testing.assert_allclose(hours.critical_value, days.critical_value)


def test_zero_bound_gives_normal_interval_and_wider_bounds_never_shrink_it():
    base = estimate(MODEL, DATA, with_uncertainty=True, noise=IID(1.0))
    zero = estimate(
        MODEL, DATA, **(OPTIONS | {"inference": BiasAware(max_curvature=0)})
    )
    fit = estimate(MODEL, DATA, **OPTIONS)
    for name in ("standard_error", "derivative", "ci_lower", "ci_upper"):
        np.testing.assert_array_equal(getattr(base, name), getattr(zero, name))
    np.testing.assert_array_equal(fit.derivative, base.derivative)
    np.testing.assert_array_equal(fit.standard_error, base.standard_error)
    assert np.all(fit.ci_lower < zero.ci_lower)
    assert np.all(fit.ci_upper > zero.ci_upper)
    assert base.bias_bound is None
    assert base.critical_value is None


def test_estimated_covariance_is_approximate_even_with_fixed_scale():
    from incline import AR1

    for noise in [None, AR1(standard_deviation=1.0)]:
        fit = estimate(MODEL, DATA, **(OPTIONS | {"noise": noise}))
        assert fit.inference.diagnostics["covariance"] == "estimated"
        assert "approximate" in fit.summary()
    flat = estimate(
        MODEL, DATA * 0, with_uncertainty=True, inference=BiasAware(max_curvature=0.1)
    )
    assert flat.inference.status == "unavailable"
    assert flat.excludes_zero.isna().all()


def test_large_bias_relative_to_noise():
    fit = estimate(MODEL, DATA, **(OPTIONS | {"noise": IID(1e-8)}))
    np.testing.assert_allclose(
        fit.critical_value - fit.bias_bound / fit.standard_error,
        norm.ppf(0.95),
        atol=1e-7,
    )


def test_replacing_an_interval_clears_curvature():
    fit = estimate(MODEL, DATA, **OPTIONS)
    normal = fit.with_uncertainty(fit.standard_error, "operator")
    assert normal.bias_bound is None
    assert normal.critical_value is None
    assert "max_curvature" not in normal.inference.diagnostics
    assert normal.inference.interval_method == "normal"


def test_legacy_correction_cannot_override_curvature_strategy():
    with pytest.raises(TypeError, match="bias_correct"):
        estimate(MODEL, DATA, bias_correct=True, **OPTIONS)
