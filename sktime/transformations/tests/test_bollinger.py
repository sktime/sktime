"""Tests for Bollinger."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["ishanpai"]
__all__ = []

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_airline
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.bollinger import Bollinger

_requires_bollinger = pytest.mark.skipif(
    not run_test_for_class(Bollinger),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


@pytest.mark.parametrize("window", [2, 12])
@pytest.mark.parametrize("k", [1, 5])
@_requires_bollinger
def test_bollinger_against_raw_implementation(window, k):
    y = load_airline()
    t = Bollinger(window=window, k=k)
    y_t = t.fit_transform(y)

    ma = y.rolling(window=window).mean()
    std = y.rolling(window=window).std()

    np.testing.assert_array_equal(y_t["moving_average"].values, ma.values)
    np.testing.assert_array_equal(y_t["upper"].values, (ma + k * std).values)
    np.testing.assert_array_equal(y_t["lower"].values, (ma - k * std).values)


@pytest.mark.parametrize(("window", "k"), [(1, 1), (12, 0), (1, 0)])
@_requires_bollinger
def test_bollinger_input_error(window, k):
    with pytest.raises(ValueError):
        Bollinger(window=window, k=k)


@pytest.mark.parametrize("memory", ["all", "latest", "none"])
@pytest.mark.parametrize(
    ("update", "update_params"), [(False, True), (True, True), (True, False)]
)
@_requires_bollinger
def test_bollinger_memory(memory, update, update_params):
    """Check rolling bands across the fit, update and transform boundaries."""
    prices = pd.Series([10.0, 12.0, 9.0, 11.0, 15.0, 14.0, 13.0])
    transformer = Bollinger(window=3, memory=memory).fit(prices.iloc[:3])
    if update:
        transformer.update(prices.iloc[3:4], update_params=update_params)

    new = prices.iloc[4:] if update else prices.iloc[3:]
    result = transformer.transform(new)

    history = new if memory == "none" else prices
    rolling = history.rolling(3)
    mean, std = rolling.mean(), rolling.std()
    expected = pd.DataFrame(
        {"moving_average": mean, "upper": mean + std, "lower": mean - std}
    )
    pd.testing.assert_frame_equal(result, expected.loc[new.index])


@pytest.mark.parametrize("fit_as_frame", [False, True])
@_requires_bollinger
def test_bollinger_mixed_containers(fit_as_frame):
    """Accept equivalent univariate inputs without changing the output columns."""
    prices = pd.Series([10.0, 12.0, 9.0, 11.0, 15.0], name="price")
    frame = prices.to_frame()
    first, second = (frame, prices) if fit_as_frame else (prices, frame)
    transformer = Bollinger(window=3).fit(first.iloc[:3])
    transformer.update(second.iloc[3:4])

    for data in (prices, frame):
        expected = Bollinger(window=3).fit_transform(data)
        pd.testing.assert_frame_equal(
            transformer.transform(data.iloc[4:]), expected.iloc[4:]
        )


@pytest.mark.parametrize("memory", ["all", "latest", "none"])
@_requires_bollinger
def test_bollinger_empty_update(memory):
    """An empty batch leaves the retained history intact."""
    prices = pd.Series([10.0, 12.0, 9.0, 11.0, 15.0])
    transformer = Bollinger(window=3, memory=memory).fit(prices.iloc[:3])
    expected = transformer.transform(prices.iloc[3:])

    assert transformer.update(prices.iloc[3:3]) is transformer
    pd.testing.assert_frame_equal(transformer.transform(prices.iloc[3:]), expected)


@pytest.mark.parametrize("memory", ["all", "latest"])
@_requires_bollinger
def test_bollinger_duplicate_updates(memory):
    """Repeated timestamps remain separate observations across updates."""
    prices = pd.Series(
        [10.0, 12.0, 9.0, 11.0, 15.0, 14.0, 13.0], index=[0, 0, 1, 2, 3, 3, 4]
    )
    transformer = Bollinger(window=3, memory=memory).fit(prices.iloc[:3])
    transformer.update(prices.iloc[3:4])

    repeated = prices.iloc[4:6]
    result = transformer.transform(repeated)
    pd.testing.assert_series_equal(
        result["moving_average"], prices.rolling(3).mean().iloc[4:6], check_names=False
    )

    transformer.update(repeated)
    transformer.update(prices.iloc[6:])
    assert transformer.transform(prices.iloc[6:])["moving_average"].iloc[0] == 14


@pytest.mark.parametrize("memory", ["all", "latest", "none"])
@_requires_bollinger
def test_bollinger_duplicate_transform(memory):
    """Selecting a repeated timestamp must not multiply the output rows."""
    prices = pd.Series([10.0, 12.0, 9.0, 11.0], index=[0, 0, 1, 2])
    result = Bollinger(window=3, memory=memory).fit_transform(prices)
    pd.testing.assert_series_equal(
        result["moving_average"], prices.rolling(3).mean(), check_names=False
    )


@pytest.mark.parametrize("memory", ["all", "latest"])
@_requires_bollinger
def test_bollinger_missing_correction(memory):
    """A missing price replaces the previous price at the same timestamp."""
    prices = pd.Series([10.0, 12.0, 9.0, 11.0, 15.0])
    transformer = Bollinger(window=2, memory=memory).fit(prices.iloc[:3])
    correction = pd.Series([np.nan], index=[2])

    assert transformer.transform(correction).isna().all().all()
    transformer.update(correction)
    assert pd.isna(transformer._history.loc[2])
    result = transformer.transform(prices.iloc[3:])
    assert result.iloc[0].isna().all()
    assert result["moving_average"].iloc[1] == 13


@pytest.mark.parametrize("memory", ["all", "latest"])
@_requires_bollinger
def test_bollinger_numpy_update(memory):
    """Unlabelled batches append even when only the latest window is retained."""
    prices = pd.Series([10.0, 12.0, 9.0, 11.0, 15.0, 14.0])
    transformer = Bollinger(window=3, memory=memory).fit(prices.iloc[:3].to_numpy())
    for i in (3, 4):
        transformer.update(prices.iloc[i : i + 1].to_numpy(), update_params=False)
        result = transformer.transform(prices.iloc[i + 1 : i + 2])
        assert result["moving_average"].iloc[0] == prices.iloc[i - 1 : i + 2].mean()


@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(5),
        pd.date_range("2025-01-01", periods=5, freq="B"),
        pd.period_range("2025-01", periods=5, freq="M"),
    ],
)
@_requires_bollinger
def test_bollinger_update_preserves_labels(index):
    """An array extends the timeline, but a labelled correction replaces a row."""
    prices = pd.DataFrame(
        {"a": [10.0, 12.0, 9.0, 11.0, 15.0], "b": [1.0, 2.0, 3.0, 4.0, 5.0]}
    )
    prices.index = index
    transformer = Bollinger(window=3).fit(prices.iloc[:3])
    transformer.update(prices.iloc[3:4].to_numpy())
    result = transformer.transform(prices.iloc[4:])
    pd.testing.assert_frame_equal(
        result["moving_average"], prices.rolling(3).mean().iloc[4:]
    )
    prices.loc[index[3], "a"] = 17.0
    transformer.update(prices.iloc[3:4])
    result = transformer.transform(prices.iloc[4:])
    pd.testing.assert_frame_equal(
        result["moving_average"], prices.rolling(3).mean().iloc[4:]
    )


@_requires_bollinger
def test_bollinger_short_window_keeps_frequency():
    """Infer the frequency before retaining only two observations."""
    dates = pd.date_range("2025-01-01", periods=5, freq="D")
    prices = pd.Series([10.0, 12.0, 9.0, 11.0, 15.0], index=dates)
    initial = prices.iloc[:3].copy()
    initial.index = pd.DatetimeIndex(initial.index, freq=None)
    transformer = Bollinger(window=2, memory="latest").fit(initial)
    transformer.update(np.array([11.0]))
    assert transformer.transform(prices.iloc[4:])["moving_average"].iloc[0] == 13


@pytest.mark.parametrize("memory", ["all", "latest"])
@pytest.mark.parametrize("freq", ["D", "B"])
@_requires_bollinger
def test_bollinger_correction_keeps_frequency(memory, freq):
    """Correcting Friday's price must not change the next observation date."""
    dates = pd.date_range("2025-01-01", periods=5, freq=freq)
    prices = pd.Series([10.0, 12.0, 9.0, 15.0, 17.0], index=dates)
    transformer = Bollinger(window=2, memory=memory).fit(prices.iloc[:3])
    transformer.update(pd.Series([11.0], index=pd.to_datetime(["2025-01-03"])))
    transformer.update(prices.iloc[3:4].to_numpy())

    # The first query overlaps the appended price, the second follows it.
    assert transformer.transform(prices.iloc[3:4])["moving_average"].iloc[0] == 13
    assert transformer.transform(prices.iloc[4:])["moving_average"].iloc[0] == 16


@pytest.mark.parametrize("memory", ["all", "latest"])
@_requires_bollinger
def test_bollinger_append_keeps_business_days(memory):
    """A Thursday update without frequency metadata still skips the weekend."""
    dates = pd.date_range("2025-01-06", periods=6, freq="B")
    prices = pd.Series([10.0, 12.0, 9.0, 11.0, 15.0, 17.0], index=dates)
    transformer = Bollinger(window=2, memory=memory).fit(prices.iloc[:3])
    transformer.update(pd.Series([11.0], index=pd.to_datetime(["2025-01-09"])))
    transformer.update(prices.iloc[4:].to_numpy())
    result = transformer.transform(prices.iloc[5:])
    assert result["moving_average"].iloc[0] == 16


@pytest.mark.parametrize(
    "timestamps", [["2025-01-02 18:00"], ["2025-01-05"], ["2025-01-04", "2025-01-04"]]
)
@_requires_bollinger
def test_bollinger_update_invalidates_frequency(timestamps):
    """An insertion, a gap or a repeated date can break regular spacing."""
    dates = pd.date_range("2025-01-01", periods=3, freq="D")
    prices = pd.Series([10.0, 12.0, 9.0], index=dates)
    transformer = Bollinger(window=2, memory="latest").fit(prices)
    transformer.update(pd.Series(11.0, index=pd.to_datetime(timestamps)))
    with pytest.raises(ValueError, match="indexed update"):
        transformer.update(np.array([15.0]))


@_requires_bollinger
def test_bollinger_irregular_dates_require_indexed_update():
    """Do not invent a timestamp if the sampling interval is unknown."""
    index = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-05"])
    transformer = Bollinger(window=2).fit(pd.Series([10.0, 12.0, 9.0], index=index))
    with pytest.raises(ValueError, match="indexed update"):
        transformer.update(np.array([11.0]))
