"""Tests for Lag transformer."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file).

__author__ = ["fkiraly"]

import itertools

import numpy as np
import pandas as pd
import pytest

from sktime.datatypes import get_examples
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.lag import Lag
from sktime.utils._testing.series import _make_series

# some examples with range vs time index, univariate vs multivariate (mv)
X_range_idx = get_examples("pd.DataFrame")[0]
X_range_idx_mv = get_examples("pd.DataFrame")[1]
X_time_idx = _make_series()
X_time_idx_mv = _make_series(n_columns=2)

# all fixtures
X_fixtures = [X_range_idx, X_range_idx_mv, X_time_idx, X_time_idx_mv]

# fixtures with time index
X_time_fixtures = [X_time_idx, X_time_idx_mv]

index_outs = ["original", "extend", "shift"]


@pytest.mark.skipif(
    not run_test_for_class(Lag),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("X", X_fixtures)
@pytest.mark.parametrize("index_out", index_outs)
def test_lag_fit_transform_out_index(X, index_out):
    """Test that index sets of fit_transform output behave as expected."""
    t = Lag(2, index_out=index_out)
    Xt = t.fit_transform(X)

    if index_out == "original":
        assert Xt.index.equals(X.index)
    elif index_out == "extend":
        assert X.index.isin(Xt.index).all()
        assert len(Xt) == len(X) + 2
    elif index_out == "shift":
        assert len(Xt) == len(X)
        assert X.index[2:].isin(Xt.index).all()
        assert not X.index[:2].isin(Xt.index).any()


@pytest.mark.skipif(
    not run_test_for_class(Lag),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("X", X_fixtures)
@pytest.mark.parametrize("index_out", index_outs)
@pytest.mark.parametrize("remember_data", [True, False])
def test_lag_fit_transform_out_values(X, index_out, remember_data):
    """Test that index sets of fit_transform output behave as expected."""
    t = Lag(2, index_out=index_out, remember_data=remember_data)
    if isinstance(X, pd.Series):
        X = pd.DataFrame(X)
    X_fit = X[:2]
    X_trafo = X[2:]
    Xt = t.fit(X_fit).transform(X_trafo)

    if index_out in ["original", "extend"]:
        if remember_data:
            np.testing.assert_equal(Xt.iloc[0].values, X_fit.iloc[0].values)
        else:  # remember_data == False
            assert all(Xt.iloc[0].isna().values)
        if len(Xt) > 2:
            np.testing.assert_equal(Xt.iloc[2].values, X_trafo.iloc[0].values)

    elif index_out == "shift":
        np.testing.assert_equal(Xt.values, X_trafo.values)


@pytest.mark.skipif(
    not run_test_for_class(Lag),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("X", X_fixtures)
@pytest.mark.parametrize("index_out", index_outs)
@pytest.mark.parametrize("lag", [2, [2, 4], [-1, 0, 5]])
def test_lag_fit_transform_columns(X, index_out, lag):
    """Test that columns of fit_transform output behave as expected."""
    t = Lag(lags=lag, index_out=index_out)
    Xt = t.fit_transform(X)

    if isinstance(lag, list):
        len_lag = len(lag)
    else:
        len_lag = 1

    def ncols(obj):
        if isinstance(obj, pd.DataFrame):
            return len(obj.columns)
        else:
            return 1

    assert ncols(Xt) == ncols(X) * len_lag


@pytest.mark.skipif(
    not run_test_for_class(Lag),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("X", X_fixtures)
@pytest.mark.parametrize("index_out", index_outs)
@pytest.mark.parametrize("lags", [2, [2, 4]])
def test_lag_fit_transform_column_names(X, index_out, lags):
    """Test expected column names."""
    t = Lag(lags=lags, index_out=index_out)
    Xt = t.fit_transform(X)

    if isinstance(Xt, pd.DataFrame):
        lag_col_names = set(Xt.columns)

        if isinstance(X, pd.DataFrame):
            col_names = X.columns
        elif isinstance(X, pd.Series):
            col_names = [X.name if X.name else 0]
        else:
            pass

        lags = [lags] if isinstance(lags, int) else lags
        expected = {
            f"lag_{lag}__{col}" for lag, col in itertools.product(lags, col_names)
        }
        assert lag_col_names == expected

    elif isinstance(Xt, pd.Series):
        assert Xt.name is None


def _reference_lag_transform(df, lags, index_out):
    """Reference general-path implementation matching upstream Lag._transform."""
    idx_orig = df.index
    xt_list = []
    for lag in lags:
        xt = df.copy()
        xt.index = df.index + lag
        idx_shifted = idx_orig + lag
        if index_out == "extend":
            xt = xt.reindex(idx_shifted.union(idx_orig))
        elif index_out == "original":
            xt = xt.reindex(idx_orig)
        xt_list.append(xt)
    out = pd.concat(
        xt_list, axis=1, keys=[f"lag_{lag}" for lag in lags], names=["lag", "variable"]
    )
    return out


@pytest.mark.skipif(
    not run_test_for_class(Lag),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_lag_fast_paths_and_remember_data():
    """Verify fast paths across RangeIndex, DatetimeIndex, large lags, and DST."""
    from pandas.testing import assert_frame_equal

    rng = np.random.default_rng(123)
    idx = pd.RangeIndex(10, 40, 1)
    df = pd.DataFrame(
        {"a": rng.standard_normal(len(idx)), "b": rng.standard_normal(len(idx))},
        index=idx,
    )

    # Positive, negative, zero, and out-of-range lags on integer RangeIndex
    for lags in [[1, 2, 5], [-3, 0, 4], [50], [-50]]:
        for index_out in ["original", "extend", "shift"]:
            for rem in [True, False]:
                t = Lag(lags=lags, index_out=index_out, remember_data=rem)
                Xt = t.fit_transform(df)
                expected = _reference_lag_transform(df, lags, index_out)
                if t.flatten_transform_index:
                    expected.columns = [
                        f"{lag_name}__{col}" for lag_name, col in expected.columns
                    ]
                assert_frame_equal(Xt, expected)

    # Duplicate lags via _transform directly (fit_transform rejects duplicate cols)
    Xt_dup = Lag(lags=[1, 1], index_out="extend", remember_data=False)._transform(df)
    assert Xt_dup.shape == (len(df) + 1, 4)

    # fit -> transform with disjoint remembered history (RangeIndex)
    t_rem = Lag(lags=[1, 2, 5], index_out="extend", remember_data=True)
    Xt_rem = t_rem.fit(df.iloc[:10]).transform(df.iloc[10:])
    assert Xt_rem.index[0] == df.index[10]
    np.testing.assert_array_equal(Xt_rem["lag_2__a"].iloc[:8], df["a"].iloc[8:16])

    # Fixed-tick DatetimeIndex (tz-naive and tz-aware)
    dti = pd.date_range("2020-01-01", periods=40, freq="h")
    df_dt = pd.DataFrame(
        {"a": rng.standard_normal(40), "b": rng.standard_normal(40)}, index=dti
    )
    for index_out in ["original", "extend"]:
        Xt_dt = Lag(
            lags=[1, 3, -2], index_out=index_out, remember_data=False
        ).fit_transform(df_dt)
        assert Xt_dt.shape[1] == 6
        if index_out == "original":
            assert Xt_dt.index.equals(dti)
            assert Xt_dt["lag_1__a"].iloc[0:1].isna().all()
            np.testing.assert_array_equal(
                Xt_dt["lag_1__a"].iloc[1:], df_dt["a"].iloc[:-1]
            )
        else:
            assert Xt_dt.index[0] == dti[0] - pd.Timedelta(hours=2)
            assert Xt_dt.index[-1] == dti[-1] + pd.Timedelta(hours=3)

    # Calendar-day tz-aware DatetimeIndex crossing DST must preserve wall-clock shift
    dti_dst = pd.date_range("2020-03-06", periods=20, freq="D", tz="US/Eastern")
    df_dst = pd.DataFrame({"a": np.arange(20, dtype=float)}, index=dti_dst)
    Xt_dst = Lag(lags=[1, 2], index_out="original", remember_data=False).fit_transform(
        df_dst
    )
    assert Xt_dst.index.equals(dti_dst)
    assert Xt_dst["lag_1__a"].iloc[0:1].isna().all()
    np.testing.assert_array_equal(Xt_dst["lag_1__a"].iloc[1:], df_dst["a"].iloc[:-1])


@pytest.mark.skipif(
    not run_test_for_class(Lag),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_lag_edge_cases_dtype_step_union_support():
    """Cover empty schemas, step>1 RangeIndex, dtypes, disjoint extend, and MS freq."""
    from pandas.testing import assert_frame_equal

    # Empty frame column union preserved in both directions
    df_empty_ab = pd.DataFrame(columns=["a", "b"], dtype=float)
    df_a = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    res_e1 = Lag(0).fit(df_empty_ab).transform(df_a)
    assert list(res_e1.columns) == ["lag_0__a", "lag_0__b"]
    assert res_e1.shape == (3, 2)
    res_e2 = Lag(0).fit(df_a).transform(df_empty_ab)
    assert list(res_e2.columns) == ["lag_0__a", "lag_0__b"]
    assert res_e2.shape == (0, 2)

    # Non-unit-step RangeIndex uses label offset semantics (not row shift)
    df_step2 = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.RangeIndex(0, 6, 2))
    Xt_s2_1 = Lag(1, index_out="original").fit_transform(df_step2)
    assert Xt_s2_1["lag_1__a"].isna().all()
    Xt_s2_2 = Lag(2, index_out="original").fit_transform(df_step2)
    np.testing.assert_array_equal(
        Xt_s2_2["lag_2__a"].to_numpy(), np.array([np.nan, 1.0, 2.0]), strict=False
    )
    assert np.isnan(Xt_s2_2["lag_2__a"].iloc[0])

    # Integer dtype preserved when remembered history covers all requested values
    df_hist = pd.DataFrame({"a": [1, 2]}, index=pd.RangeIndex(0, 2))
    df_cur = pd.DataFrame({"a": [3, 4]}, index=pd.RangeIndex(2, 4))
    Xt_int = Lag(1, index_out="original").fit(df_hist).transform(df_cur)
    assert Xt_int["lag_1__a"].dtype == np.dtype(np.int64)
    assert Xt_int["lag_1__a"].tolist() == [2, 3]

    dti = pd.date_range("2020-01-01", periods=4, freq="D")
    Xt_int_dt = (
        Lag(1, index_out="original")
        .fit(pd.DataFrame({"a": [1, 2]}, index=dti[:2]))
        .transform(pd.DataFrame({"a": [3, 4]}, index=dti[2:]))
    )
    assert Xt_int_dt["lag_1__a"].dtype == np.dtype(np.int64)
    assert Xt_int_dt["lag_1__a"].tolist() == [2, 3]

    # Empty transform input with remember_data=True in extend mode stays empty
    df10 = pd.DataFrame({"a": np.arange(10, dtype=float)})
    Xt_empty_ext = (
        Lag([1, 2], index_out="extend", remember_data=True)
        .fit(df10)
        .transform(df10.iloc[:0])
    )
    assert Xt_empty_ext.shape == (0, 2)

    # Named RangeIndex keeps its index name
    df_named = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0]}, index=pd.RangeIndex(0, 3, 1, name="time")
    )
    assert Lag(1, index_out="extend").fit_transform(df_named).index.name == "time"
    assert Lag(1, index_out="original").fit_transform(df_named).index.name == "time"

    # Non-float and mixed dtypes in extend preserve pandas dtypes & missing sentinels
    Xt_int_ext = Lag(1, index_out="extend").fit_transform(
        pd.DataFrame({"a": [1, 2, 3]})
    )
    assert Xt_int_ext["lag_1__a"].dtype == np.dtype(np.float64)
    Xt_bool_ext = Lag([1, 2], index_out="extend").fit_transform(
        pd.DataFrame({"b": [True, False, True]})
    )
    assert Xt_bool_ext["lag_1__b"].dtype == np.dtype(object)
    assert pd.isna(Xt_bool_ext["lag_1__b"].iloc[-1])

    df_mix = pd.DataFrame(
        {
            "s": ["x", "y", "z"],
            "f32": np.array([1, 2, 3], dtype=np.float32),
            "f64": np.array([1, 2, 3], dtype=np.float64),
        }
    )
    Xt_mix = Lag(1, index_out="extend").fit_transform(df_mix)
    assert Xt_mix["lag_1__f32"].dtype == np.dtype(np.float32)
    assert Xt_mix["lag_1__f64"].dtype == np.dtype(np.float64)
    assert Xt_mix["lag_1__s"].iloc[1:].tolist() == ["x", "y", "z"]

    # Remembered data with extra column in extend mode
    df_ab = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}, index=pd.RangeIndex(0, 2))
    df_only_a = pd.DataFrame({"a": [5.0, 6.0]}, index=pd.RangeIndex(2, 4))
    Xt_extra = (
        Lag(1, index_out="extend", remember_data=True).fit(df_ab).transform(df_only_a)
    )
    assert list(Xt_extra.columns) == ["lag_1__a", "lag_1__b"]
    assert Xt_extra.shape == (3, 2)
    assert Xt_extra["lag_1__b"].iloc[0] == 4.0
    assert Xt_extra["lag_1__b"].iloc[1:].isna().all()

    # Per-lag support mask in extend mode with mixed-sign lags
    df8 = pd.DataFrame({"a": np.arange(8, dtype=float)}, index=pd.RangeIndex(0, 8))
    df2 = pd.DataFrame({"a": np.arange(8, 10, dtype=float)}, index=pd.RangeIndex(8, 10))
    Xt_mask = (
        Lag([-2, 2], index_out="extend", remember_data=True).fit(df8).transform(df2)
    )
    expected_mask = pd.DataFrame(
        {
            "lag_-2__a": [8.0, 9.0, np.nan, np.nan, np.nan, np.nan],
            "lag_2__a": [np.nan, np.nan, 6.0, 7.0, 8.0, 9.0],
        },
        index=pd.RangeIndex(6, 12, 1),
    )
    assert_frame_equal(Xt_mask, expected_mask)

    # Calendar-start DatetimeIndex (MS) shifts by X.index.freq consistently
    idx_ms = pd.date_range("2020-01-01", periods=5, freq="MS")
    df_ms = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=idx_ms)
    Xt_ms_orig = Lag(1, index_out="original").fit_transform(df_ms)
    assert Xt_ms_orig["lag_1__a"].iloc[0:1].isna().all()
    np.testing.assert_array_equal(Xt_ms_orig["lag_1__a"].iloc[1:], [1.0, 2.0, 3.0, 4.0])
    Xt_ms_shift = Lag(1, index_out="shift").fit_transform(df_ms)
    expected_ms_idx = pd.date_range("2020-02-01", periods=5, freq="MS")
    assert Xt_ms_shift.index.equals(expected_ms_idx)
    np.testing.assert_array_equal(Xt_ms_shift["lag_1__a"], [1.0, 2.0, 3.0, 4.0, 5.0])
    Xt_ms_ext = Lag(1, index_out="extend").fit_transform(df_ms)
    expected_ms_ext_idx = pd.date_range("2020-01-01", periods=6, freq="MS")
    assert Xt_ms_ext.index.equals(expected_ms_ext_idx)
