"""Tests for the Repeat splitter composition."""

import pandas as pd
import pytest

from sktime.forecasting.model_evaluation import evaluate
from sktime.forecasting.naive import NaiveForecaster
from sktime.split import SlidingWindowSplitter
from sktime.split.compose import Repeat


@pytest.mark.parametrize("mode", ["entry", "sequence"])
def test_repeat_preserves_forecasting_horizon_in_evaluate(mode):
    """Repeated folds should predict at the wrapped splitter's test indices."""
    y = pd.Series(range(10), dtype=float)
    base_cv = SlidingWindowSplitter(window_length=3, fh=[2, 4], step_length=2)
    cv = Repeat(base_cv, times=2, mode=mode)

    results = evaluate(
        NaiveForecaster(), cv=cv, y=y, return_data=True, error_score="raise"
    )

    assert len(results) == 2 * base_cv.get_n_splits(y)
    for y_test, y_pred in zip(results["y_test"], results["y_pred"], strict=True):
        assert y_pred.index.equals(y_test.index)
