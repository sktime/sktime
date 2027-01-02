#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Unit tests for Bootrstapping transformers."""

__author__ = ["ltsaprounis"]

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_airline
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.bootstrap import (
    MovingBlockBootstrapTransformer,
    STLBootstrapTransformer,
)
from sktime.transformations.bootstrap._mbb import (
    _get_series_name,
    _moving_block_bootstrap,
)

y = load_airline()
y_index = y.index


@pytest.mark.skipif(
    not run_test_for_class(STLBootstrapTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_bootstrapping_transformer_no_seasonal_period():
    """Tests that an exception is raised if sp<2."""
    with pytest.raises(NotImplementedError) as ex:
        transformer = STLBootstrapTransformer(sp=1)
        transformer.fit(y)

        assert "STLBootstrapTransformer does not support non-seasonal data" == ex.value


@pytest.mark.skipif(
    not run_test_for_class(STLBootstrapTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_bootstrapping_transformer_series_shorter_than_sp():
    """Tests that an exception is raised if sp>len(y)."""
    with pytest.raises(ValueError) as ex:
        transformer = STLBootstrapTransformer(sp=12)
        transformer.fit(y.iloc[1:9])

        msg = "STLBootstrapTransformer requires that sp is greater than the length of X"

        assert msg == ex.value


@pytest.mark.skipif(
    not run_test_for_class([STLBootstrapTransformer, MovingBlockBootstrapTransformer]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "transformer_class", [STLBootstrapTransformer, MovingBlockBootstrapTransformer]
)
def test_block_length_exception(transformer_class):
    """Tests that a Value error is raised when block_length is smaller than len(X)."""
    msg = (
        f"{transformer_class.__name__} requires that block_length"
        " is greater than the length of X"
    )
    with pytest.raises(ValueError) as ex:
        transformer = transformer_class(block_length=12)
        transformer.fit_transform(y.iloc[1:9])

        assert msg == ex.value


index_return_actual_true = pd.MultiIndex.from_product(
    [["actual", "synthetic_0", "synthetic_1"], y_index]
)
index_return_actual_false = pd.MultiIndex.from_product(
    [["synthetic_0", "synthetic_1"], y_index]
)


@pytest.mark.skipif(
    not run_test_for_class([STLBootstrapTransformer, MovingBlockBootstrapTransformer]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "transformer_class, return_actual, expected_index",
    [
        (
            MovingBlockBootstrapTransformer,
            True,
            index_return_actual_true,
        ),
        (
            STLBootstrapTransformer,
            True,
            index_return_actual_true,
        ),
        (
            MovingBlockBootstrapTransformer,
            False,
            index_return_actual_false,
        ),
        (
            STLBootstrapTransformer,
            False,
            index_return_actual_false,
        ),
    ],
)
def test_bootstrap_transformers_panel_format(
    transformer_class, return_actual, expected_index
):
    """Tests that the final panel has the right index."""
    transformer = transformer_class(n_series=2, return_actual=return_actual)
    y_hat = transformer.fit_transform(y)
    assert expected_index.equals(y_hat.index) and (y_hat.columns[0] == y.name)


@pytest.mark.skipif(
    not run_test_for_class(MovingBlockBootstrapTransformer),
    reason="run only if the bootstrap transformer has changed",
)
@pytest.mark.parametrize("block_length", [1, 5])
@pytest.mark.parametrize("replacement", [False, True])
@pytest.mark.parametrize("return_actual", [False, True])
@pytest.mark.parametrize("return_indices", [False, True])
def test_moving_block_panel_matches_samples(
    block_length, replacement, return_actual, return_indices
):
    """Rows, positions and subsequent random draws match individual samples."""
    series = pd.Series(
        np.arange(29, dtype=np.float32) / 2,
        index=pd.period_range("2020-01", periods=29, freq="M"),
        name="sales",
    )
    rng = np.random.RandomState(42)
    transformer = MovingBlockBootstrapTransformer(
        n_series=12,
        block_length=block_length,
        sampling_replacement=replacement,
        return_actual=return_actual,
        return_indices=return_indices,
        random_state=rng,
    )
    actual = transformer.fit_transform(series)

    reference_rng = np.random.RandomState(42)
    frames = {}
    if return_actual:
        frames["actual"] = series.to_frame()
        if return_indices:
            frames["actual"]["resampled_index"] = range(len(series))
    for i in range(12):
        sample, indices = _moving_block_bootstrap(
            series, block_length, replacement, reference_rng, return_indices=True
        )
        frame = sample.to_frame(name=series.name)
        if return_indices:
            frame["resampled_index"] = indices
        frames[f"synthetic_{i}"] = frame
    expected = pd.concat(frames, names=["series_id", "time_index"])
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert rng.randint(1_000_000) == reference_rng.randint(1_000_000)


@pytest.mark.skipif(
    not run_test_for_class(MovingBlockBootstrapTransformer),
    reason="run only if the bootstrap transformer has changed",
)
def test_moving_block_actual_only():
    """An empty set of draws can still return the original observations."""
    transformer = MovingBlockBootstrapTransformer(n_series=0, return_indices=True)
    actual = transformer.fit_transform(y)
    expected = y.to_frame().assign(resampled_index=range(len(y)))
    pd.testing.assert_frame_equal(
        actual.loc["actual"], expected.rename_axis("time_index")
    )

    transformer.set_params(return_actual=False)
    with pytest.raises(ValueError):
        transformer.fit_transform(y)


@pytest.mark.skipif(
    not run_test_for_class([STLBootstrapTransformer, MovingBlockBootstrapTransformer]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "block_length, replacement", [(1, True), (5, True), (1, False), (5, False)]
)
def test_moving_block_bootstrap(block_length, replacement):
    """Tests for the _moving_block_bootstrap.

    1. the output series has the same index as the input
    2. basic checks for the distribution of the bootstrapped values
       i.e. actual min/max >= bootstrapped min/max
    """
    y_hat = _moving_block_bootstrap(
        y, block_length=block_length, replacement=replacement
    )
    assert (
        y_hat.index.equals(y_index)
        & (y_hat.max() <= y.max())
        & (y_hat.min() >= y.min())
    )


@pytest.mark.skipif(
    not run_test_for_class([STLBootstrapTransformer, MovingBlockBootstrapTransformer]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("ts", [y, y.to_frame()])
def test_get_series_name(ts):
    """Test _get_series_name returns the right string."""
    assert _get_series_name(ts) == "Number of airline passengers"
