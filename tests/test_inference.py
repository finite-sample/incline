"""Public inference contracts shared by every facade."""

import numpy as np
import pandas as pd
import pytest

from incline import BiasCorrected, Loess, estimate, estimate_trend, loess_trend

DF = pd.DataFrame({"value": np.random.default_rng(41).normal(size=50)})


@pytest.mark.parametrize(
    "option", [{"n_bootstrap": 5}, {"random_state": 7}, {"confidence_level": 0.7}]
)
def test_unused_controls(option):
    for call in [
        lambda: estimate(Loess(), DF, with_uncertainty=False, **option),
        lambda: loess_trend(DF, with_uncertainty=False, **option),
        lambda: estimate_trend(DF, method="loess", with_uncertainty=False, **option),
    ]:
        with pytest.raises(ValueError, match=next(iter(option))):
            call()


def test_report():
    point = estimate(Loess(), DF, with_uncertainty=False)
    assert point.inference.status == "not_requested"
    assert point.excludes_zero.isna().all()
    with pytest.warns(UserWarning, match="noise"):
        flat = estimate(Loess(), DF * 0)
    assert flat.inference.status == "unavailable"
    assert "noise" in flat.summary()
    assert flat.excludes_zero.isna().all()
    kwargs = {"with_uncertainty": True, "n_bootstrap": 20, "random_state": 5}
    fit = estimate(Loess(), DF, **kwargs)
    assert fit.inference.interval_method == "normal"
    assert fit.inference.diagnostics["successful"] == 20
    assert fit.inference.status == "available"
    assert not fit.excludes_zero.isna().any()
    assert (~fit.excludes_zero).any()
    for frame in [
        loess_trend(DF, **kwargs),
        estimate_trend(DF, method="loess", **kwargs),
    ]:
        pd.testing.assert_frame_equal(fit.to_frame(DF), frame)


def test_partial_rows_and_explicit_zero_scale():
    from dataclasses import replace

    from incline import IID

    fit = estimate(Loess(robust=False), DF, with_uncertainty=True, noise=IID(1.0))
    se = fit.standard_error.copy()
    se[:2] = [np.nan, 0.0]
    partial = replace(fit, standard_error=se)
    assert partial.inference.status == "partial"
    assert partial.excludes_zero.isna().sum() == 2
    assert partial.to_frame().interval_reason.notna().sum() == 2
    deterministic = estimate(
        Loess(robust=False), DF, with_uncertainty=True, noise=IID(0.0)
    )
    assert deterministic.inference.diagnostics["noise_scale"] == "supplied"
    assert deterministic.excludes_zero.isna().all()


def test_failed_bootstrap_draws_counted(monkeypatch):
    original = Loess.evaluate
    calls = 0

    def fail_once(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("bad replicate")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Loess, "evaluate", fail_once)
    with pytest.warns(UserWarning, match="1 of 8"):
        fit = estimate(
            Loess(), DF, with_uncertainty=True, random_state=9, n_bootstrap=8
        )
    d = fit.inference.diagnostics
    assert (d["requested"], d["attempted"], d["successful"], d["failed"]) == (
        8,
        8,
        7,
        1,
    )


def test_linear_controls_and_pilot():
    linear = Loess(robust=False)
    with pytest.raises(ValueError, match="n_bootstrap"):
        estimate(linear, DF, with_uncertainty=True, n_bootstrap=200)
    with pytest.raises(ValueError, match="random_state"):
        estimate(linear, DF, with_uncertainty=True, random_state=2)
    fit = estimate(linear, DF, inference=BiasCorrected(), with_uncertainty=False)
    assert fit.inference.diagnostics["pilot_scale"] == pytest.approx(0.1)
    assert fit.inference.status == "not_requested"


def test_noise_sources_and_scope():
    from incline import AR1, Heteroskedastic, LocalPolynomial

    linear = LocalPolynomial()
    for noise, scale, phi in [
        (AR1(phi=0.2), "estimated", "supplied"),
        (AR1(standard_deviation=1.0), "supplied", "estimated"),
        (Heteroskedastic(), "estimated", None),
    ]:
        result = estimate(linear, DF, noise=noise, with_uncertainty=True)
        assert result.inference.diagnostics["noise_scale"] == scale
        assert result.inference.diagnostics.get("phi_source") == phi
    band = estimate(
        linear, DF, with_uncertainty=True, simultaneous=True, random_state=4
    )
    assert band.inference.interval_method == "simulated_band"
    assert band.inference.scope == "simultaneous"


def test_native_posterior_is_distinct_from_sampling_uncertainty():
    from incline import StateSpace

    fit = estimate(StateSpace(), DF, with_uncertainty=True)
    assert fit.inference.interval_method == "posterior"
    assert fit.inference.uncertainty_method == "native"
    assert "posterior" in fit.inference.target
    with pytest.raises(ValueError, match="n_bootstrap"):
        estimate(StateSpace(), DF, with_uncertainty=True, n_bootstrap=12)


@pytest.mark.parametrize("strategy", [True, "auto", {}, BiasCorrected])
def test_unknown_strategies_never_fall_back(strategy):
    with pytest.raises(TypeError, match="inference"):
        estimate(Loess(), DF, inference=strategy)


@pytest.mark.parametrize("scale", [0, -0.1, 1.1, np.nan, True])
def test_invalid_pilot_scale(scale):
    with pytest.raises(ValueError, match="pilot_scale"):
        BiasCorrected(pilot_scale=scale)


@pytest.mark.parametrize("key", ["bias_correct", "pilot_scale", "max_curvature"])
def test_removed_keywords_rejected_everywhere(key):
    from incline import LocalPolynomial, local_polynomial_trend

    for call in (estimate_trend, local_polynomial_trend):
        with pytest.raises(TypeError, match=key):
            call(DF, **{key: 0.1})
    with pytest.raises(TypeError, match=key):
        estimate(LocalPolynomial(), DF, **{key: 0.1})


def test_error_model_is_independent_of_strategy():
    from incline import AR1, IID, BiasAware, LocalPolynomial

    for strategy in (None, BiasCorrected(), BiasAware(max_curvature=0.02)):
        iid = estimate(LocalPolynomial(), DF, inference=strategy, noise=IID(1.0))
        ar = estimate(
            LocalPolynomial(),
            DF,
            inference=strategy,
            noise=AR1(phi=0.5, standard_deviation=1.0),
        )
        np.testing.assert_array_equal(ar.derivative, iid.derivative)
        assert not np.allclose(ar.standard_error, iid.standard_error)
        assert ar.inference.interval_method == iid.inference.interval_method
        assert ar.inference.confidence_level == 0.95
        assert ar.inference.scope == "pointwise"


@pytest.mark.parametrize(
    ("options", "replacement"),
    [
        ({"bias_correct": True}, "inference=BiasCorrected()"),
        (
            {"bias_correct": True, "pilot_scale": 0.1},
            "inference=BiasCorrected(pilot_scale=0.1)",
        ),
        ({"max_curvature": 0.5}, "inference=BiasAware(max_curvature=0.5)"),
        ({"bias_correct": False}, "omit bias_correct"),
    ],
)
def test_removed_bias_controls_explain_migration(options, replacement):
    from incline import LocalPolynomial, TimeAxis

    model = LocalPolynomial()
    for call in (
        lambda: estimate(model, DF, **options),
        lambda: estimate_trend(DF, **options),
        lambda: model.fit(TimeAxis.positional(len(DF)), DF.value.to_numpy(), **options),
    ):
        with pytest.raises(TypeError) as error:
            call()
        assert replacement in str(error.value)


def test_attached_bootstrap_errors_use_a_pointwise_normal_interval():
    point = estimate(Loess(), DF, with_uncertainty=False)
    se = np.full(len(DF), 0.25)
    fitted = point.with_uncertainty(se, "bootstrap")
    np.testing.assert_allclose(fitted.ci_upper, point.derivative + 1.95996398454 * se)
    assert fitted.inference.uncertainty_method == "bootstrap"
    assert fitted.inference.interval_method == "normal"
    with pytest.raises(ValueError, match="simultaneous"):
        point.with_uncertainty(se, "bootstrap", simultaneous=True)
