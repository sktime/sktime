"""Tests for the column order of X in panel estimators."""

import numpy as np
import pandas as pd
import pytest

from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier
from sktime.classification.early_classification.base import BaseEarlyClassifier
from sktime.regression.distance_based import KNeighborsTimeSeriesRegressor


def _make_data():
    """Panel with an informative column "a" and a noise column "b"."""
    rng = np.random.default_rng(42)
    y = np.arange(20) % 2
    index = pd.MultiIndex.from_product(
        [range(20), range(10)], names=["instance", "time"]
    )
    a = np.repeat(y, 10) * 10.0 + rng.normal(scale=0.1, size=200)
    b = rng.normal(scale=0.1, size=200)
    return pd.DataFrame({"a": a, "b": b}, index=index), y


@pytest.mark.parametrize(
    "estimator_class",
    [KNeighborsTimeSeriesClassifier, KNeighborsTimeSeriesRegressor],
)
def test_predict_X_column_order(estimator_class):
    """Reordering the columns of X must not change predictions."""
    X, y = _make_data()
    estimator = estimator_class(distance="euclidean").fit(X, y)

    y_pred = estimator.predict(X)
    y_pred_reordered = estimator.predict(X[["b", "a"]])

    np.testing.assert_array_equal(y_pred, y_pred_reordered)

def test_predict_X_column_order_nan_label():
    """Columns are also aligned if one of the column names is NaN."""
    X, y = _make_data()
    X.columns = [np.nan, 1.0]
    classifier = KNeighborsTimeSeriesClassifier(distance="euclidean").fit(X, y)

    y_pred = classifier.predict(X)
    y_pred_reordered = classifier.predict(X.iloc[:, ::-1])

    np.testing.assert_array_equal(y_pred, y_pred_reordered)


def test_predict_X_column_order_df_list():
    """Columns are also aligned if X is a list of DataFrames."""
    X, y = _make_data()
    X_list = [X.loc[i] for i in range(len(y))]
    classifier = KNeighborsTimeSeriesClassifier(distance="euclidean").fit(X_list, y)

    y_pred = classifier.predict(X_list)
    y_pred_reordered = classifier.predict([x[["b", "a"]] for x in X_list])

    np.testing.assert_array_equal(y_pred, y_pred_reordered)


def test_early_classifier_predict_input_check():
    """BaseEarlyClassifier borrows the predict input check of BaseClassifier."""
    X = np.zeros((2, 1, 5))

    X_inner = BaseEarlyClassifier()._check_convert_X_for_predict(X)

    assert X_inner.shape == X.shape
