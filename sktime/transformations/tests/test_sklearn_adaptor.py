"""Tests for TabularToSeriesAdaptor."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["mloning"]

import numpy as np
import pytest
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
def test_inverse_transform_fit_in_transform():
    """Test inverse_transform with fit_in_transform=True does not fail."""
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    X = pd.DataFrame(
        {"a": np.arange(1.0, 13.0), "b": np.arange(10.0, 22.0)},
        index=pd.period_range("2000-01", periods=12, freq="M"),
    )
    t = TabularToSeriesAdaptor(StandardScaler(), fit_in_transform=True)

    Xt = t.fit_transform(X)
    Xi = t.inverse_transform(Xt)

    assert Xi.shape == X.shape
    # inverse_transform refits on Xt, which already has mean 0 and std 1,
    # so the inverse maps Xt back to itself
    np.testing.assert_allclose(np.asarray(Xi), np.asarray(Xt))
