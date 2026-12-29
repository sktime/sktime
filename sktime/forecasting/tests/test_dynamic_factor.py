"""Tests the DynamicFactor model."""

import pytest
from pandas.testing import assert_frame_equal

from sktime.datasets import load_longley
from sktime.forecasting.dynamic_factor import DynamicFactor
from sktime.tests.test_switch import run_test_for_class

__author__ = ["yarnabrina"]

HISTORY_LENGTH = 10
PREDICTION_LENGTH = 6

K_FACTORS = 1
FACTOR_ORDER = 1

COVERAGES = [0.95, 0.99]

_, MULTIVARIATE_DF = load_longley()

TARGET_COLUMNS = ["GNPDEFL", "GNP"]
FEATURE_COLUMNS = ["UNEMP", "POP"]

ENDOGENOUS_DF = MULTIVARIATE_DF[TARGET_COLUMNS]
EXOGENOUS_DF = MULTIVARIATE_DF[FEATURE_COLUMNS]

TRAIN_Y = ENDOGENOUS_DF[:HISTORY_LENGTH]
TRAIN_X = EXOGENOUS_DF[:HISTORY_LENGTH]

PREDICT_X = EXOGENOUS_DF[HISTORY_LENGTH : (HISTORY_LENGTH + PREDICTION_LENGTH)]


def compare_predictions_against_statsmodels(
    sktime_point_predictions, sktime_interval_predictions, statsmodels_predictions
) -> None:
    """Compare predictions from ``sktime`` wrapper against ``statsmodels`` estimator.

    Notes
    -----
    * compare point predictions - predictive mean
    * compare confidence intervals for multiple coverage values, viz. ``COVERAGES``
    """
    statsmodels_point_predictions = statsmodels_predictions.predicted_mean
    assert_frame_equal(sktime_point_predictions, statsmodels_point_predictions)

    for coverage in COVERAGES:
        statsmodels_interval_predictions = statsmodels_predictions.conf_int(
            alpha=(1 - coverage)
        )

        for target in TARGET_COLUMNS:
            sktime_results = sktime_interval_predictions.xs(
                (target, coverage), axis="columns"
            )

            statsmodels_results = statsmodels_interval_predictions.filter(
                regex=f"{target}$"
            )
            statsmodels_results.columns = ["lower", "upper"]

            assert_frame_equal(sktime_results, statsmodels_results)


@pytest.mark.skipif(
    not run_test_for_class(DynamicFactor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_DynamicFactor_without_exogenous_variables():
    """Test ``DynamicFactor`` in absence of exogenous variables."""
    from statsmodels.tsa.statespace.dynamic_factor import (
        DynamicFactor as _DynamicFactor,
    )

    unfitted_sktime_model = DynamicFactor(
        k_factors=K_FACTORS, factor_order=FACTOR_ORDER
    )
    fitted_sktime_model = unfitted_sktime_model.fit(TRAIN_Y)

    sktime_point_predictions = fitted_sktime_model.predict(
        fh=range(1, PREDICTION_LENGTH + 1)
    )
    sktime_interval_predictions = fitted_sktime_model.predict_interval(
        fh=range(1, PREDICTION_LENGTH + 1), coverage=COVERAGES
    )

    unfitted_statsmodels_model = _DynamicFactor(TRAIN_Y, K_FACTORS, FACTOR_ORDER)
    fitted_statsmodels_model = unfitted_statsmodels_model.fit()

    statsmodels_predictions = fitted_statsmodels_model.get_prediction(
        start=HISTORY_LENGTH, end=HISTORY_LENGTH + PREDICTION_LENGTH - 1
    )

    compare_predictions_against_statsmodels(
        sktime_point_predictions, sktime_interval_predictions, statsmodels_predictions
    )


@pytest.mark.skipif(
    not run_test_for_class(DynamicFactor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_DynamicFactor_with_exogenous_variables():
    """Test ``DynamicFactor`` in presence of exogenous variables."""
    from statsmodels.tsa.statespace.dynamic_factor import (
        DynamicFactor as _DynamicFactor,
    )

    unfitted_sktime_model = DynamicFactor(
        k_factors=K_FACTORS, factor_order=FACTOR_ORDER
    )
    fitted_sktime_model = unfitted_sktime_model.fit(TRAIN_Y, X=TRAIN_X)

    sktime_point_predictions = fitted_sktime_model.predict(
        fh=range(1, PREDICTION_LENGTH + 1), X=PREDICT_X
    )
    sktime_interval_predictions = fitted_sktime_model.predict_interval(
        fh=range(1, PREDICTION_LENGTH + 1), X=PREDICT_X, coverage=COVERAGES
    )

    unfitted_statsmodels_model = _DynamicFactor(
        TRAIN_Y, K_FACTORS, FACTOR_ORDER, exog=TRAIN_X
    )
    fitted_statsmodels_model = unfitted_statsmodels_model.fit()

    statsmodels_predictions = fitted_statsmodels_model.get_prediction(
        start=HISTORY_LENGTH, end=HISTORY_LENGTH + PREDICTION_LENGTH - 1, exog=PREDICT_X
    )

    compare_predictions_against_statsmodels(
        sktime_point_predictions, sktime_interval_predictions, statsmodels_predictions
    )


@pytest.mark.skipif(
    not run_test_for_class(DynamicFactor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_DynamicFactor_with_integer_index():
    """Check DynamicFactor with a non-zero-based integer index, see #11111.

    statsmodels 0.15 no longer accepts a plain integer index, so the adapter
    must coerce it to a ``pd.RangeIndex`` also for multivariate data.
    """
    import numpy as np
    import pandas as pd

    np.random.seed(13455)
    y = pd.DataFrame(
        np.random.rand(30, 2) + 1.0,
        columns=TARGET_COLUMNS,
        index=pd.Index(np.arange(5, 35)),
    )

    forecaster = DynamicFactor(k_factors=K_FACTORS, factor_order=FACTOR_ORDER)
    forecaster.fit(y)
    y_pred = forecaster.predict(fh=3)

    assert y_pred.shape == (3, 2)
    pd.testing.assert_index_equal(y_pred.index, pd.Index([35, 36, 37]))


@pytest.mark.skipif(
    not run_test_for_class(DynamicFactor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_DynamicFactor_default_full_output_no_futurewarning():
    """Regression test for default full_output causing FutureWarning.

    statsmodels 0.15 deprecates full_output=False. The sktime default was False
    while the docstring claimed True. Changing the default to True removes the
    warning without changing predictions.
    """
    import warnings

    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    y = pd.DataFrame(rng.normal(size=(60, 2)), columns=["a", "b"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        DynamicFactor().fit(y, fh=[1, 2, 3])

    future_warnings = [
        w
        for w in caught
        if issubclass(w.category, FutureWarning) and "full_output" in str(w.message)
    ]
    assert len(future_warnings) == 0
