"""Tests for the Aurora forecaster."""

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_airline
from sktime.forecasting.aurora import AuroraForecaster, _samples_to_empirical
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.parametrize(
    "samples, varnames, expected",
    [
        (
            np.array([[[1, 2], [3, 4]]]),
            ["target"],
            {
                (0, 10): [1],
                (0, 20): [2],
                (1, 10): [3],
                (1, 20): [4],
            },
        ),
        (
            np.array(
                [
                    [[1, 2], [3, 4]],
                    [[10, 20], [30, 40]],
                ]
            ),
            ["target", "other"],
            {
                (0, 10): [1, 10],
                (0, 20): [2, 20],
                (1, 10): [3, 30],
                (1, 20): [4, 40],
            },
        ),
    ],
)
@pytest.mark.parametrize("marginal", [True, False])
def test_samples_to_empirical(samples, varnames, expected, marginal):
    """Samples map to the matching sample/time position and variable column."""
    pytest.importorskip("skpro")
    index = pd.Index([10, 20], name="time")
    pred_dist = _samples_to_empirical(samples, index, varnames, marginal)

    assert list(pred_dist.spl.columns) == varnames
    assert pred_dist.spl.index.names == ["sample", "time"]
    assert pred_dist.index.name == "time"
    assert pred_dist.time_indep is marginal
    for position, values in expected.items():
        assert pred_dist.spl.loc[position, varnames].to_numpy().tolist() == values


@pytest.mark.parametrize("multivariate", [False, True])
@pytest.mark.skipif(
    not run_test_for_class(AuroraForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_aurora_predict_proba_and_quantiles(multivariate):
    """Real Aurora samples yield an Empirical distribution and bounded quantiles."""
    from skpro.distributions.empirical import Empirical

    y = load_airline()
    if multivariate:
        y = pd.concat(
            [y.rename("airline"), (y * 10).rename("airline_scaled")],
            axis=1,
        )
        varnames = ["airline", "airline_scaled"]
    else:
        varnames = [y.name]

    fh = [1, 2, 4]
    alpha = [0.1, 0.5, 0.9]
    forecaster = AuroraForecaster(num_samples=10).fit(y)

    pred_dist = forecaster.predict_proba(fh=fh)
    pred_quantiles = forecaster.predict_quantiles(fh=fh, alpha=alpha)
    expected_index = pd.PeriodIndex(
        [y.index[-1] + step for step in fh],
        freq=y.index.freq,
        name=y.index.name,
    )

    assert isinstance(pred_dist, Empirical)
    pd.testing.assert_index_equal(pred_dist.index, expected_index)
    assert list(pred_dist.columns) == varnames
    assert pred_dist.spl.notna().all().all()

    samples = pred_dist.spl.to_numpy().reshape(10, len(fh), len(varnames))
    distribution_quantiles = (
        pred_dist.quantile(alpha=alpha)
        .to_numpy()
        .reshape(len(fh), len(varnames), len(alpha))
    )
    sample_min = samples.min(axis=0)
    sample_max = samples.max(axis=0)
    assert np.all(distribution_quantiles >= sample_min[:, :, np.newaxis])
    assert np.all(distribution_quantiles <= sample_max[:, :, np.newaxis])

    expected_quantile_columns = [
        (varname, level) for varname in varnames for level in alpha
    ]
    pd.testing.assert_index_equal(pred_quantiles.index, expected_index)
    assert list(pred_quantiles.columns) == expected_quantile_columns
    assert pred_quantiles.notna().all().all()
    quantiles = pred_quantiles.to_numpy().reshape(len(fh), len(varnames), len(alpha))
    assert np.all(np.diff(quantiles, axis=2) >= 0)
