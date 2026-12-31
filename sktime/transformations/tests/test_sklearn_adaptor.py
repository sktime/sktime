"""Tests for TabularToSeriesAdaptor."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["mloning"]

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.preprocessing import PowerTransformer

from sktime.datasets import load_airline
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.adapt import TabularToSeriesAdaptor


@pytest.mark.skipif(
    not run_test_for_class([TabularToSeriesAdaptor, PowerTransformer]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_boxcox_transform():
    """Test whether adaptor based transformer behaves like the raw wrapped method."""
    from scipy.stats import boxcox

    y = load_airline()
    t = TabularToSeriesAdaptor(PowerTransformer(method="box-cox", standardize=False))
    actual = t.fit_transform(y)

    expected, _ = boxcox(np.asarray(y))  # returns fitted lambda as second output
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(
    not run_test_for_class(TabularToSeriesAdaptor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_inverse_transform_label_encoder():
    """Test inverse_transform with LabelEncoder returns the original labels."""
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder

    X = pd.Series(
        [20.0, 10.0, 30.0, 10.0, 20.0],
        index=pd.period_range("2000-01", periods=5, freq="M"),
    )
    t = TabularToSeriesAdaptor(LabelEncoder())

    Xt = t.fit_transform(X)
    Xi = t.inverse_transform(Xt)

    np.testing.assert_array_equal(np.asarray(Xi).ravel(), X.to_numpy())


class _DoubleY(BaseEstimator):
    """Transformer taking only y, with an inverse that needs float input."""

    def fit(self, y):
        self.is_fitted_ = True
        return self

    def transform(self, y):
        return y * 2

    def inverse_transform(self, y):
        y = y.copy()
        y /= 2
        return y


@pytest.mark.skipif(
    not run_test_for_class(TabularToSeriesAdaptor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_inverse_transform_y_only_keeps_float():
    """Test inverse_transform does not cast to int for other y-only transformers."""
    import pandas as pd

    X = pd.Series(
        [1.0, 2.0, 3.0], index=pd.period_range("2000-01", periods=3, freq="M")
    )
    t = TabularToSeriesAdaptor(_DoubleY())

    Xi = t.inverse_transform(t.fit_transform(X))

    np.testing.assert_array_equal(np.asarray(Xi).ravel(), X.to_numpy())
