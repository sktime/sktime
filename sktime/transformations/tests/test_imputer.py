#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Unit tests of Imputer functionality."""

import numpy as np
import pandas as pd
import pytest

from sktime.datatypes import get_examples
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.compose import TransformByLevel
from sktime.transformations.impute import Imputer
from sktime.utils._testing.forecasting import make_forecasting_problem
from sktime.utils._testing.hierarchical import _make_hierarchical

y, X = make_forecasting_problem(make_X=True)

X.iloc[3, 0] = np.nan
X.iloc[3, 1] = np.nan
X.iloc[0, 1] = np.nan
X.iloc[-1, 1] = np.nan

y.iloc[3] = np.nan
y.iloc[0] = np.nan
y.iloc[-1] = np.nan

z = _make_hierarchical(hierarchy_levels=(3,), n_columns=3)

z.iloc[3] = np.nan
z.iloc[0] = np.nan
z.iloc[-1] = np.nan


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("forecaster", [None, "NaiveForecaster"])
@pytest.mark.parametrize("value", [None, 1])
@pytest.mark.parametrize("Z", [y, X, z])
@pytest.mark.parametrize(
    "method",
    [
        "drift",
        "linear",
        "nearest",
        "constant",
        "mean",
        "median",
        "backfill",
        "pad",
        "random",
        "forecaster",
    ],
)
def test_imputer(method, Z, value, forecaster):
    """Test univariate and multivariate Imputer with all methods."""
    if forecaster == "NaiveForecaster" or method == "forecaster":
        from sktime.forecasting.naive import NaiveForecaster

        forecaster = NaiveForecaster()

    value = 1 if method == "constant" else value
    t = Imputer(method=method, forecaster=forecaster, value=value)
    y_hat = t.fit_transform(Z)
    assert not y_hat.isnull().to_numpy().any()


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "method",
    [
        "linear",
        "nearest",
        "mean",
        "median",
        "backfill",
        "pad",
    ],
)
def test_impute_multiindex(method):
    """Test for data leakage in case of pd-multiindex data.

    Failure case in bug #6224
    """
    df = get_examples(mtype="pd-multiindex")[0].copy()
    df.iloc[:3, :] = np.nan  # instance 0 entirely missing
    df.iloc[3:4, :] = np.nan  # instance 1 first timepoint missing
    df.iloc[8:, :] = np.nan  # instance 2 last timepoint missing

    imp = Imputer(method=method)
    df_imp = imp.fit_transform(df)

    # instance 0 entirely missing, so it should remain missing
    assert np.array_equal(df.iloc[:3, :], df_imp.iloc[:3, :], equal_nan=True)

    # instance 1 and 2 should not have any missing values
    assert not df_imp.iloc[3:, :].isna().any().any()

    # test consistency between applying the imputer to every instance separately,
    # vs applying them to the panel
    imp_tbl = TransformByLevel(Imputer(method=method))
    df_imp_tbl = imp_tbl.fit_transform(df)
    assert np.array_equal(df_imp, df_imp_tbl, equal_nan=True)


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_imputer_forecaster_y():
    """Test that forecaster imputer works with y.

    Failure case in bug #5284.
    """
    from sklearn.linear_model import LinearRegression

    from sktime.datasets import load_airline
    from sktime.forecasting.compose import YfromX

    X = load_airline()
    y = load_airline()

    model_reg = YfromX(LinearRegression())
    model_reg.fit(X, y)
    transformer = Imputer(method="forecaster", forecaster=model_reg)

    transformer.fit(X=X, y=y)
    transformer.transform(X=X, y=y)


@pytest.mark.skipif(not run_test_for_class(Imputer), reason="run if changed")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_random_imputer_uses_fitted_ranges(dtype):
    """Held-out values must not determine the distribution of the fills."""
    train = pd.DataFrame({"a": [10, 12, 18], "b": [-3.25, 0.1, 1.25]})
    imputer = Imputer(method="random", random_state=42).fit(train)
    train.iloc[-1] = 1000
    test = pd.DataFrame(
        {"b": [34.5, np.nan, 82.1], "a": [100.0, np.nan, 140.0]},
        index=[3, 4, 5],
        dtype=dtype,
    )
    expected = test.copy()
    expected.loc[4, "a"] = np.random.RandomState(42).randint(10, 18)
    expected.loc[4, "b"] = dtype(np.random.RandomState(42).uniform(-3.25, 1.25))

    pd.testing.assert_frame_equal(imputer.transform(test), expected)
    pd.testing.assert_frame_equal(imputer.transform(test.loc[[4]]), expected.loc[[4]])
    assert test.loc[4].isna().all()


@pytest.mark.skipif(not run_test_for_class(Imputer), reason="run if changed")
def test_random_imputer_missing_training_values():
    """Exclude missing codes from the training range, including empty columns."""
    train = pd.DataFrame(
        {"a": [-99, 4, 8], "b": [np.nan, -99, np.nan], "label": ["x", "y", "z"]}
    )
    test = pd.DataFrame({"a": [-99.0, 50.0], "b": [np.nan, 100.0], "label": ["p", "q"]})
    imputer = Imputer(method="random", random_state=42, missing_values=-99)
    result = imputer.fit(train).transform(test)

    expected = test.copy()
    expected.loc[0, "a"] = 6.0
    pd.testing.assert_frame_equal(result, expected)
    assert not imputer.get_tag("capability:missing_values:removes")


@pytest.mark.skipif(not run_test_for_class(Imputer), reason="run if changed")
@pytest.mark.parametrize(
    "train, dtype, first, expected",
    [
        ([1.3, 2.6], "Int32", 1, 1.7869021545015713),
        ([1.3, 1.3], "Int16", 1, 1.3),
        ([400, 600], "UInt8", 1, 502),
        ([1.3, 2.6], "UInt64", 2**60 + 1, 1.7869021545015713),
        ([1.3, 1e40], "float32", 1, 3.745401188473625e39),
        (
            [3, 4 * 10**10],
            "float64",
            1,
            np.random.RandomState(42).randint(3, 4 * 10**10, dtype=np.int64),
        ),
    ],
)
def test_random_imputer_dtype_promotion(train, dtype, first, expected):
    """Accommodate the fitted range and preserve the observed values exactly."""
    imputer = Imputer(method="random", random_state=42).fit(pd.Series(train))
    test = pd.Series([first, np.nan, 3], dtype=dtype)
    result = imputer.transform(test)
    assert int(result.iloc[0]) == first
    assert np.isfinite(result.iloc[1])
    assert float(result.iloc[1]) == pytest.approx(expected)
    assert result.iloc[2] == 3
    assert test.isna().iloc[1]
