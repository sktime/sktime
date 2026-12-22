# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for transforming new or revised observations with STL and MSTL."""

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.detrend import MSTL, STLTransformer

pytestmark = pytest.mark.skipif(
    not run_test_for_class([STLTransformer, MSTL]),
    reason="run only with the required dependencies and relevant changes",
)


@pytest.mark.parametrize(
    "cls, params",
    [
        (STLTransformer, {"sp": 7, "robust": True}),
        (MSTL, {"periods": [3, 7]}),
        (MSTL, {"periods": None}),
    ],
)
@pytest.mark.parametrize("components", [False, True])
@pytest.mark.parametrize("batch", ["future", "overlap", "subset", "revision"])
def test_transform_requested_observations(cls, params, components, batch):
    """Use the fitted history for context and return just the requested rows."""
    time = pd.date_range("2022-01-01", periods=60, freq="D", name="day")
    x = pd.Series(np.random.default_rng(0).normal(size=60), index=time, name="load")
    train = x.iloc[:48].copy()
    t = cls(**params, return_components=components)
    fitted = t.fit_transform(train)
    if batch == "future":
        request = x.iloc[48:]
    elif batch == "overlap":
        request = x.iloc[42:].copy()
        request.iloc[:6] += 3
    elif batch == "subset":
        request = x.iloc[5:23:2]
    else:
        # Include in-place changes to the object supplied to fit.
        request = train
        request.iloc[-5:] += 4

    full = x.iloc[:48] if batch in ("subset", "revision") else x
    full = full.copy()
    full.loc[request.index] = request
    expected = t.clone().fit_transform(full).reindex(request.index)
    actual = t.transform(request)
    compare = (
        pd.testing.assert_frame_equal if components else pd.testing.assert_series_equal
    )
    compare(actual, expected)
    compare(t.transform(x.iloc[:48]), fitted)


def test_mstl_stl_kwargs():
    """STL iteration options must also apply to decompositions after fit."""
    options = {"inner_iter": 1, "outer_iter": 2, "robust": True}
    series = pd.Series(np.random.default_rng(0).normal(size=60))
    t = MSTL(periods=[3, 7], stl_kwargs=options.copy(), return_components=True)
    t.fit(series.iloc[:48])
    assert t.stl_kwargs == options
    expected = MSTL(periods=[3, 7], stl_kwargs=options, return_components=True)
    pd.testing.assert_frame_equal(
        t.transform(series.iloc[48:]), expected.fit_transform(series).iloc[48:]
    )


def test_mstl_sparse_dates_use_fitted_period():
    """The combined index can be irregular even when training dates are regular."""
    index = pd.date_range("2020-01-01", periods=60, freq="D")
    x = pd.Series(np.random.default_rng(0).normal(size=60), index=index)
    train, request = x.iloc[:48], x.iloc[[49, 51, 59]]
    actual = MSTL(return_components=True).fit(train).transform(request)
    expected = MSTL(periods=7, return_components=True).fit_transform(
        pd.concat([train, request])
    )
    pd.testing.assert_frame_equal(actual, expected.reindex(request.index))


@pytest.mark.parametrize(
    "cls, params", [(STLTransformer, {"sp": 7}), (MSTL, {"periods": [3, 7]})]
)
def test_stl_panel_transform(cls, params):
    """A multivariate panel can have a different requested window per instance."""
    x = pd.DataFrame({"load": np.arange(60.0), "cost": np.arange(60.0) ** 2})
    keys = ["west", "east"]
    train = pd.concat([x.iloc[:48], x.iloc[3:51] + 20], keys=keys)
    request = pd.concat([x.iloc[48:], x.iloc[51:] + 20], keys=keys)
    full = pd.concat([x, x.iloc[3:] + 20], keys=keys)
    expected = cls(**params).fit_transform(full).reindex(request.index)
    actual = cls(**params).fit(train).transform(request)
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize(
    "cls, params", [(STLTransformer, {"sp": 7}), (MSTL, {"periods": [3, 7]})]
)
@pytest.mark.parametrize("components", [False, True])
def test_stl_duplicate_timestamps(cls, params, components):
    """Match observations in occurrence order at a repeated timestamp."""
    index = pd.Index(np.repeat(np.arange(24), 2), name="time")
    x = pd.Series(np.arange(48.0), index=index, name="load")
    t = cls(**params, return_components=components)
    fitted = t.fit_transform(x)
    compare = (
        pd.testing.assert_frame_equal if components else pd.testing.assert_series_equal
    )
    compare(t.transform(x.iloc[[4]]), fitted.iloc[[4]])

    # Replace only the first observation at time 2 and both at time 3.
    rows = [4, 6, 7]
    request = (x.iloc[rows] + 10).rename_axis("requested")
    updated = x.copy()
    updated.iloc[rows] += 10
    expected = t.clone().fit_transform(updated).iloc[rows]
    compare(t.transform(request), expected.rename_axis("requested"))
