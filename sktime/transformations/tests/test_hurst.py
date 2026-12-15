"""Tests for HurstExponentTransformer."""

import numpy as np
import pandas as pd
import pytest

from sktime.transformations.hurst import HurstExponentTransformer


def test_rs_matches_classical_rescaled_range():
    """R/S estimate should match classical non-overlapping R/S analysis."""
    x = np.random.default_rng(42).normal(size=8192)
    scales = [4, 8, 16, 32, 64, 128, 256, 512]

    model = HurstExponentTransformer(method="rs", lags=scales).fit(pd.Series(x))

    # classical reference
    rs = []
    for n in scales:
        windows = x.reshape(-1, n)
        centered = windows - windows.mean(axis=1, keepdims=True)
        cumulative = np.cumsum(centered, axis=1)
        cumulative = np.column_stack([np.zeros(len(windows)), cumulative])
        rs.append(np.mean(np.ptp(cumulative, axis=1) / windows.std(axis=1, ddof=1)))
    reference = np.polyfit(np.log(scales), np.log(rs), 1)[0]

    assert model.hurst_estimate_ == pytest.approx(reference, rel=1e-6)


def test_rs_simple_window():
    """Single-window classical example: [4,4,4,0,0,0]."""
    # mean 2, cumdev path [0,2,4,6,4,2,0], range 6
    # sample std of window = sqrt(24/5) ≈ 2.19089, R/S ≈ 2.7386
    x = np.array([4.0, 4.0, 4.0, 0.0, 0.0, 0.0])
    model = HurstExponentTransformer(method="rs")
    rs = model._calculate_rs(pd.Series(x), 6)
    expected = 6.0 / np.std(x, ddof=1)
    assert rs == pytest.approx(expected, rel=1e-9)


def test_rs_centers_windows_with_large_offsets():
    """Small differences survive centering around a large offset."""
    X = pd.Series([1e16, 1e16 + 2])
    model = HurstExponentTransformer()

    assert model._calculate_rs(X, 2) == pytest.approx(1 / np.sqrt(2))


def test_rs_preserves_lags_when_a_scale_has_no_valid_windows():
    """Fit each finite R/S value against the lag that produced it."""
    X = pd.Series([0.0] * 14 + [1.0])
    model = HurstExponentTransformer(method="rs", lags=[2, 3, 5])

    # Lag 2 discards the final value. At lags 3 and 5, the lone varying
    # window ends with 1, yielding R/S = (lag - 1) / sqrt(lag).
    rs_3 = 2 / np.sqrt(3)
    rs_5 = 4 / np.sqrt(5)
    expected = np.log(rs_5 / rs_3) / np.log(5 / 3)

    result = model.fit_transform(X)

    assert result.loc[0, "hurst_exponent"] == pytest.approx(expected)
    assert np.isnan(model.confidence_interval_).all()
    assert np.isnan(result.loc[0, "confidence_interval_lower"])
    assert np.isnan(result.loc[0, "confidence_interval_upper"])


@pytest.mark.parametrize("lags", [[2, 3], [2, 2]])
def test_rs_requires_two_distinct_valid_lags(lags):
    """Reject degenerate regressions after dropping invalid scales."""
    # Lag 3 discards the final observation, so only lag 2 has usable data.
    X = pd.Series([0.0] * 9 + [1.0])
    model = HurstExponentTransformer(method="rs", lags=lags)

    with pytest.raises(ValueError, match="at least two distinct valid R/S lags"):
        model.fit(X)


def test_rs_rejects_constant_decimal_series():
    """Rounding error in centering must not turn a constant series into data."""
    model = HurstExponentTransformer(method="rs", lags=range(2, 13))
    X = pd.Series([0.1] * 100)

    with pytest.raises(ValueError, match="at least two distinct valid R/S lags"):
        model.fit(X)


def test_plot_log_log_drops_lag_with_no_valid_rs_windows(monkeypatch):
    """Keep valid scatter points and the fitted line at matching lags."""
    plt = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.setattr(plt, "show", lambda: None)
    X = pd.Series([0.0] * 14 + [1.0])
    model = HurstExponentTransformer(method="rs", lags=[2, 3, 5]).fit(X)

    model.plot_log_log(X)
    figure = plt.gcf()
    try:
        ax = figure.axes[0]
        expected_lags = np.log([3, 5])
        expected_rs = np.log([2 / np.sqrt(3), 4 / np.sqrt(5)])
        (line,) = ax.get_lines()
        np.testing.assert_allclose(line.get_xdata(), expected_lags)
        np.testing.assert_allclose(line.get_ydata(), expected_rs)
        np.testing.assert_allclose(
            ax.collections[0].get_offsets(),
            np.column_stack([expected_lags, expected_rs]),
        )
    finally:
        plt.close(figure)


def test_plot_log_log_requires_valid_measurements():
    """Report that no logarithm can be plotted for a constant series."""
    pytest.importorskip("matplotlib.pyplot")
    model = HurstExponentTransformer(method="rs", lags=[2, 3]).fit(
        pd.Series(np.arange(12, dtype=float))
    )

    with pytest.raises(ValueError, match="Need positive finite values"):
        model.plot_log_log(pd.Series(np.ones(12)))


@pytest.mark.parametrize(
    ("lags", "expected_lags"), [(None, [2, 3, 4]), ([2, 3, 8], [2, 3])]
)
def test_plot_log_log_uses_effective_lags(lags, expected_lags, monkeypatch):
    """Plot the same effective lags as fit for default and explicit settings."""
    plt = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.setattr(plt, "show", lambda: None)
    length = 4 if lags is None else 8
    X = pd.Series(np.arange(length, dtype=float))
    model = HurstExponentTransformer(lags=lags).fit(X)

    try:
        model.plot_log_log(X)
        (line,) = plt.gca().get_lines()
        np.testing.assert_allclose(line.get_xdata(), np.log(expected_lags))
    finally:
        plt.close()
