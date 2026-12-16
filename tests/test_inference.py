"""Public inference contracts shared by every facade."""

import numpy as np
import pandas as pd
import pytest
from incline import Loess, estimate, estimate_trend, loess_trend

DF = pd.DataFrame({"value": np.random.default_rng(41).normal(size=50)})


@pytest.mark.parametrize(
    "option", [{"n_bootstrap": 5}, {"random_state": 7}, {"confidence_level": 0.7}]
)
def test_unused_controls(option):
    for call in [
        lambda: estimate(Loess(), DF, **option),
        lambda: loess_trend(DF, **option),
        lambda: estimate_trend(DF, method="loess", **option),
    ]:
        with pytest.raises(ValueError, match=next(iter(option))):
            call()


def test_report():
    point = estimate(Loess(), DF)
    assert point.inference.status == "not_requested"
    assert point.excludes_zero.isna().all()
    with pytest.warns(UserWarning, match="noise"):
        flat = estimate(Loess(), DF * 0, with_uncertainty=True)
    assert flat.inference.status == "unavailable"
    assert "noise" in flat.summary()
    assert flat.excludes_zero.isna().all()
    kwargs = dict(with_uncertainty=True, n_bootstrap=20, random_state=5)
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
