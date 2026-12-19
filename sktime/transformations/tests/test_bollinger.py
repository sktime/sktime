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


@pytest.mark.skipif(
    not run_test_for_class(Bollinger),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("window", [2, 12])
@pytest.mark.parametrize("k", [1, 5])
def test_bollinger_against_raw_implementation(window, k):
    y = load_airline()
    t = Bollinger(window=window, k=k)
    y_t = t.fit_transform(y)

    ma = y.rolling(window=window).mean()
    std = y.rolling(window=window).std()

    np.testing.assert_array_equal(y_t["moving_average"].values, ma.values)
    np.testing.assert_array_equal(y_t["upper"].values, (ma + k * std).values)
    np.testing.assert_array_equal(y_t["lower"].values, (ma - k * std).values)


@pytest.mark.skipif(
    not run_test_for_class(Bollinger),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(("window", "k"), [(1, 1), (12, 0), (1, 0)])
def test_bollinger_input_error(window, k):
    with pytest.raises(ValueError):
        Bollinger(window=window, k=k)


@pytest.mark.skipif(
    not run_test_for_class(Bollinger),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("memory", ["all", "latest", "none"])
@pytest.mark.parametrize(
    ("update", "update_params"), [(False, True), (True, True), (True, False)]
)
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


@pytest.mark.skipif(
    not run_test_for_class(Bollinger),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fit_as_frame", [False, True])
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


@pytest.mark.skipif(
    not run_test_for_class(Bollinger),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("memory", ["all", "latest", "none"])
def test_bollinger_empty_update(memory):
    """An empty batch leaves the retained history intact."""
    prices = pd.Series([10.0, 12.0, 9.0, 11.0, 15.0])
    transformer = Bollinger(window=3, memory=memory).fit(prices.iloc[:3])
    expected = transformer.transform(prices.iloc[3:])

    assert transformer.update(prices.iloc[3:3]) is transformer
    pd.testing.assert_frame_equal(transformer.transform(prices.iloc[3:]), expected)
