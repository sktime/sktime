#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Unit tests of Imputer functionality."""

import numpy as np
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


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "method",
    ["drift", "linear", "nearest", "mean", "median", "random", "ffill", "constant"],
)
def test_imputer_transform_unseen_instances(method):
    """Imputer.transform works on a panel larger than the one seen in fit."""
    rng = np.random.default_rng(0)
    train = rng.uniform(size=(3, 10, 20))
    test = rng.uniform(size=(5, 10, 20))
    test[2, :, 5] = np.nan

    kwargs = {"value": -1.0} if method == "constant" else {}
    out = Imputer(method=method, **kwargs).fit(train).transform(test)

    assert out.shape == test.shape
    assert not np.isnan(out).any()


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "method", ["drift", "linear", "nearest", "mean", "median", "ffill"]
)
def test_imputer_transform_unseen_instances_multiindex(method):
    """Imputer.transform accepts an unseen instance in a pd-multiindex panel."""
    import pandas as pd

    index = pd.MultiIndex.from_product(
        [["a", "b"], range(5)], names=["instance", "time"]
    )
    values = np.arange(10, dtype=float).reshape(10, 1)
    train = pd.DataFrame(values, index=index, columns=["x"])

    test_index = pd.MultiIndex.from_product(
        [["a", "b", "c"], range(5)], names=["instance", "time"]
    )
    test_values = np.arange(15, dtype=float).reshape(15, 1)
    test = pd.DataFrame(test_values, index=test_index, columns=["x"])
    test.iloc[1, 0] = np.nan
    test.iloc[12, 0] = np.nan

    out = Imputer(method=method).fit(train).transform(test)

    assert out.index.equals(test.index)
    assert not out.isna().any().any()

    if method in ("mean", "median"):
        expected_seen, expected_unseen = 2.0, 12.0
        assert out.loc[("a", 1), "x"] == expected_seen
        assert out.loc[("c", 2), "x"] == expected_unseen


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_imputer_transform_preserves_fitted_statistics():
    """mean, median and drift use data seen in fit when transforming."""
    import pandas as pd

    train = pd.DataFrame({"x": [1.0, 3.0, 5.0]})
    test = pd.DataFrame({"x": [np.nan]}, index=[3])

    for method in ["mean", "median"]:
        out = Imputer(method=method).fit(train).transform(test)
        assert out.loc[3, "x"] == 3.0

    out = Imputer(method="drift").fit(train).transform(test)
    assert not out.isna().any().any()


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_imputer_random_constant_integer():
    """Random imputation handles an integer-valued column with one value."""
    import pandas as pd

    X = pd.DataFrame({"x": [2.0, 2.0, np.nan, 2.0]})
    out = Imputer(method="random", random_state=0).fit_transform(X)
    assert not out.isna().any().any()
    assert out.loc[2, "x"] == 2.0


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_imputer_transform_seen_instance_uses_fitted_history():
    """Fitted history is reused for seen instances when instances are added."""
    import pandas as pd

    train_index = pd.MultiIndex.from_product(
        [["a", "b"], range(5)], names=["instance", "time"]
    )
    train = pd.DataFrame(
        {"x": np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=float)},
        index=train_index,
    )
    test_index = pd.MultiIndex.from_product(
        [["a", "b", "c"], range(5)], names=["instance", "time"]
    )
    test_values = [10, 10, 10, 10, 10, 2, 2, 2, 2, 2, 5, 5, 5, 5, 5]
    test = pd.DataFrame({"x": np.array(test_values, dtype=float)}, index=test_index)
    test.loc[("a", 2), "x"] = np.nan
    test.loc[("c", 2), "x"] = np.nan

    imputer = Imputer(method="drift").fit(train)
    transform_index = imputer.transformers_.index.copy()
    out = imputer.transform(test)
    out_again = imputer.transform(test)

    assert np.isclose(out.loc[("a", 2), "x"], 1.0)
    assert np.isclose(out.loc[("c", 2), "x"], 5.0)
    assert np.isclose(out_again.loc[("a", 2), "x"], 1.0)
    assert imputer.transformers_.index.equals(transform_index)


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_imputer_transform_replaced_instance_labels():
    """Unseen instances are fitted on transform data when labels change."""
    import pandas as pd

    train_index = pd.MultiIndex.from_product(
        [["a", "b", "c"], range(5)], names=["instance", "time"]
    )
    train_values = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
    train = pd.DataFrame({"x": np.array(train_values, dtype=float)}, index=train_index)
    test_index = pd.MultiIndex.from_product(
        [["a", "b", "d"], range(5)], names=["instance", "time"]
    )
    test_values = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4]
    test = pd.DataFrame({"x": np.array(test_values, dtype=float)}, index=test_index)
    test.loc[("d", 2), "x"] = np.nan

    out = Imputer(method="drift").fit(train).transform(test)

    assert np.isclose(out.loc[("d", 2), "x"], 4.0)


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_imputer_drift_normalizes_missing_values_sentinel():
    """Configured missing values are normalized before preparing the drift target."""
    import pandas as pd

    X = pd.DataFrame({"x": [0.0, 1.0, -999.0, 3.0, 4.0]})
    out = Imputer(method="drift", missing_values=-999).fit_transform(X)
    expected = Imputer(method="drift").fit_transform(X.replace(-999.0, np.nan))

    assert np.allclose(out.to_numpy(), expected.to_numpy())


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_imputer_drift_missing_values_zero():
    """A zero sentinel is normalized before the drift forecaster is fitted."""
    import pandas as pd

    X = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})
    Xt = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0, 5.0]}, index=[1, 2, 3, 4, 5])
    out = Imputer(method="drift", missing_values=0).fit(X).transform(Xt)
    expected = Imputer(method="drift").fit(X.replace(0.0, np.nan)).transform(Xt)

    assert np.allclose(out.to_numpy(), expected.to_numpy())


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_imputer_unseen_instance_named_like_column():
    """An unseen instance whose key ends like the column name is fitted anew."""
    import pandas as pd

    train_index = pd.MultiIndex.from_product(
        [["A"], ["a", "b"], range(5)], names=["group", "instance", "time"]
    )
    train = pd.DataFrame({"x": np.ones(10)}, index=train_index)

    test_index = pd.MultiIndex.from_product(
        [["A"], ["a", "b", "transformers"], range(5)],
        names=["group", "instance", "time"],
    )
    test = pd.DataFrame(
        {"x": np.concatenate([np.ones(5), np.full(5, 2.0), np.full(5, 99.0)])},
        index=test_index,
    )
    test.loc[("A", "transformers", 2), "x"] = np.nan

    out = Imputer(method="drift").fit(train).transform(test)

    assert np.isclose(out.loc[("A", "transformers", 2), "x"], 99.0)


@pytest.mark.skipif(
    not run_test_for_class(Imputer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_imputer_forecaster_y_hierarchical_panel():
    """Exogenous y is paired positionally for hierarchical X and Panel y."""
    import pandas as pd
    from sklearn.linear_model import LinearRegression

    from sktime.forecasting.compose import YfromX

    t = np.arange(5.0)
    x_index = pd.MultiIndex.from_product(
        [["g"], ["a", "b"], range(5)], names=["group", "instance", "time"]
    )
    x_train = pd.DataFrame(
        {"x": np.concatenate([2 * t + 1, 2 * (t + 10) + 1])}, index=x_index
    )
    y_index = pd.MultiIndex.from_product(
        [["a", "b"], range(5)], names=["instance", "time"]
    )
    y_train = pd.DataFrame({"x": np.concatenate([t, t + 10])}, index=y_index)
    imputer = Imputer(method="forecaster", forecaster=YfromX(LinearRegression())).fit(
        x_train, y_train
    )

    test_index = pd.MultiIndex.from_product(
        [["g"], ["a", "b", "c"], range(5)], names=["group", "instance", "time"]
    )
    test = pd.DataFrame(
        {
            "x": np.concatenate(
                [
                    [1.0, np.nan, 5.0, 7.0, 9.0],
                    [21.0, 23.0, np.nan, 27.0, 29.0],
                    [41.0, np.nan, 45.0, 47.0, 49.0],
                ]
            )
        },
        index=test_index,
    )
    y_test_index = pd.MultiIndex.from_product(
        [["a", "b", "c"], range(5)], names=["instance", "time"]
    )
    y_test = pd.DataFrame(
        {"x": np.concatenate([t, t + 10, t + 20])}, index=y_test_index
    )

    out = imputer.transform(test, y_test)

    assert np.isclose(out.loc[("g", "a", 1), "x"], 3.0)
    assert np.isclose(out.loc[("g", "c", 1), "x"], 42.4)

    relabel_index = pd.MultiIndex.from_product(
        [["g"], ["a", "d"], range(5)], names=["group", "instance", "time"]
    )
    relabel = pd.DataFrame(
        {
            "x": np.concatenate(
                [[1.0, np.nan, 5.0, 7.0, 9.0], [21.0, np.nan, 25.0, 27.0, 29.0]]
            )
        },
        index=relabel_index,
    )
    y_relabel_index = pd.MultiIndex.from_product(
        [["a", "b"], range(5)], names=["instance", "time"]
    )
    y_relabel = pd.DataFrame({"x": np.concatenate([t, t + 10])}, index=y_relabel_index)

    out = imputer.transform(relabel, y_relabel)

    assert np.isclose(out.loc[("g", "a", 1), "x"], 3.0)
    assert np.isclose(out.loc[("g", "d", 1), "x"], 22.4)
