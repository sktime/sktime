"""Regression tests for indexed predictions in RecursiveReductionForecaster."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from sktime.forecasting.compose import RecursiveReductionForecaster
from sktime.tests.test_switch import run_test_module_changed

pytestmark = [
    pytest.mark.skipif(
        not run_test_module_changed("sktime.forecasting.compose._reduce"),
        reason="run only if the reduction module has changed",
    ),
    pytest.mark.filterwarnings("ignore:RecursiveReductionForecaster is experimental"),
]


@pytest.mark.parametrize("stores", [["a", "z"], ["z", "a"]])
@pytest.mark.parametrize("fh", [[-2, 0], [1, 2, 4], [-2, 0, 2, 4]])
def test_recursive_reduction_store_order(stores, fh):
    """Each store's predictions follow its own unit slope, including skipped steps."""
    index = pd.MultiIndex.from_product([stores, range(6)], names=["store", "day"])
    base = {"a": 10.0, "z": 100.0}
    y = pd.DataFrame({"sales": [base[s] + t for s, t in index]}, index=index)
    f = RecursiveReductionForecaster(
        LinearRegression(), window_length=1, pooling="global"
    ).fit(y)
    actual = f.predict(fh)
    expected_idx = pd.MultiIndex.from_product(
        [sorted(stores), [5 + h for h in fh]], names=index.names
    )
    expected = pd.DataFrame(
        {"sales": [base[s] + t for s, t in expected_idx]}, index=expected_idx
    )
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("pooling", ["global", "panel"])
def test_recursive_reduction_hierarchical_exogenous(pooling):
    """Match each prediction to its exogenous row across a hierarchy."""
    index = pd.MultiIndex.from_product(
        [["east", "west"], ["a", "z"], range(10)], names=["region", "store", "day"]
    )
    X = pd.DataFrame({"driver": np.random.default_rng(7).normal(size=40)}, index=index)
    y = (3 * X + 5).rename(columns={"driver": "sales"})
    train = index.get_level_values("day") < 7
    f = RecursiveReductionForecaster(
        LinearRegression(), window_length=2, pooling=pooling
    ).fit(y[train], X=X[train])
    actual = f.predict([-2, 0, 1, 3], X=X[~train])
    expected = y[index.get_level_values("day").isin([4, 6, 7, 9])].sort_index()
    pd.testing.assert_frame_equal(actual.sort_index(), expected)


@pytest.mark.parametrize("panel", [False, True])
@pytest.mark.parametrize("fh", [[-1, 0], [1, 3], [-1, 0, 2]])
def test_recursive_reduction_mean_index(panel, fh):
    """Without a complete training window, broadcast the fitted mean by label."""
    index = pd.RangeIndex(11, 14, name="day")
    expected_idx = pd.Index([13 + h for h in fh], name="day")
    if panel:
        index = pd.MultiIndex.from_product([["z", "a"], index], names=["store", "day"])
        expected_idx = pd.MultiIndex.from_product(
            [["a", "z"], expected_idx], names=index.names
        )
    y = pd.DataFrame({"sales": 10.0 + np.arange(len(index))}, index=index)
    f = RecursiveReductionForecaster(
        LinearRegression(), window_length=5, impute_method=None, pooling="global"
    ).fit(y)
    actual = f.predict(fh)
    expected = pd.DataFrame({"sales": y["sales"].mean()}, index=expected_idx)
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("missing", [("a", 6), ("z", 7)])
def test_recursive_reduction_missing_exogenous_row(missing):
    """Recursive predictions need predictors for intervening steps of each store."""
    index = pd.MultiIndex.from_product([["a", "z"], range(9)], names=["store", "day"])
    X = pd.DataFrame({"driver": np.arange(len(index), dtype=float)}, index=index)
    y = (2 * X + 1).rename(columns={"driver": "sales"})
    train = index.get_level_values("day") < 6
    f = RecursiveReductionForecaster(
        LinearRegression(), window_length=1, pooling="global"
    ).fit(y[train], X=X[train])
    with pytest.raises(ValueError, match="intermediate steps") as exc:
        f.predict([2, 3], X=X[~train].drop(index=missing))
    assert str(missing) in str(exc.value)
    assert not f.get_tag("capability:non_contiguous_X")
    expected = y[index.get_level_values("day") >= 7]
    pd.testing.assert_frame_equal(f.predict([2, 3], X=X[~train]), expected)


def test_recursive_reduction_pandas_predictions():
    """The regressor's default integer labels must not replace forecast labels."""

    class _FrameRegressor(LinearRegression):
        def predict(self, X):
            return pd.DataFrame(super().predict(X))

    index = pd.RangeIndex(21, 31, name="day")
    y = pd.DataFrame({"sales": np.arange(10.0)}, index=index)
    f = RecursiveReductionForecaster(_FrameRegressor(), window_length=1).fit(y)
    expected = pd.DataFrame(
        {"sales": [8.0, 9.0, 10.0, 11.0]}, index=pd.RangeIndex(29, 33, name="day")
    )
    pd.testing.assert_frame_equal(f.predict([-1, 0, 1, 2]), expected)
