"""Tests for fABBA time series compression."""

import numpy as np
import pytest

from sktime.transformations.fabba import FABBA


@pytest.mark.parametrize("max_len", [None, 511])
@pytest.mark.parametrize("offset", [0.0, 1e12])
def test_compression_block_preserves_pieces(monkeypatch, max_len, offset):
    """Check that batching preserves the segment lengths, increments and errors."""
    t = np.linspace(0.0, 1.0, 1200)
    series = (offset + t + 0.02 * np.sin(10 * np.pi * t))[:, None]
    transformer = FABBA(tolerance=0.1, max_len=max_len)

    with monkeypatch.context() as unbatched:
        unbatched.setattr(
            FABBA, "_compression_block_fits", staticmethod(lambda *args: False)
        )
        expected = transformer._custom_compress(series)

    block_fits = FABBA._compression_block_fits
    accepted = []

    def track_block(*args):
        fits = block_fits(*args)
        accepted.append(fits)
        return fits

    monkeypatch.setattr(FABBA, "_compression_block_fits", staticmethod(track_block))
    assert transformer._custom_compress(series) == expected
    assert any(accepted)


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("peak", [270, 700])
def test_compression_block_near_tolerance(direction, peak):
    """Keep the split decision when an endpoint's error is close to the limit."""
    series = np.zeros((800, 1))
    series[peak, 0] = 1.0

    # Before the peak the series is flat. At the peak, the line from
    # index zero suddenly ramps up, and its error is close to the limit.
    # The later peak falls after the first flat block has been accepted.
    residual = (1.0 / peak) * np.arange(peak + 1) - series[: peak + 1, 0]
    limit = (np.inner(residual, residual) - np.finfo(float).eps) / (peak - 1)
    transformer = FABBA(tolerance=limit * (1 + direction * 1e-12))

    pieces = transformer._custom_compress(series)
    expected_length = peak - 1 if direction < 0 else len(series) - 1
    assert pieces[0][0] == expected_length
