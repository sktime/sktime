# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the moving-window MMD change point detector."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from sklearn.metrics.pairwise import rbf_kernel

from sktime.detection.mmd import MMDCPD
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(not run_test_for_class(MMDCPD), reason="run if changed")


@pytest.mark.parametrize("w", [1, 3, 8])
@pytest.mark.parametrize("p, bandwidth", [(1, 0.75), (3, None)])
def test_mmd_matches_dense_kernel(w, p, bandwidth):
    """Compare every valid split with the defining three kernel averages."""
    rng = np.random.RandomState(42)
    index = pd.date_range("2020-01-01", periods=16, freq="D", name="day")
    X = pd.DataFrame(rng.normal(size=(16, p)), index=index)
    detector = MMDCPD(window_size=w, bandwidth=bandwidth).fit(X)
    scores = detector.transform_scores(X)

    width = np.sqrt(p) if bandwidth is None else bandwidth
    kernel = rbf_kernel(X, gamma=1 / (2 * width**2))
    expected = np.full(len(X), np.nan)
    for t in range(w, len(X) - w + 1):
        left, right = slice(t - w, t), slice(t, t + w)
        expected[t] = (
            kernel[left, left].mean()
            + kernel[right, right].mean()
            - 2 * kernel[left, right].mean()
        )
    assert scores.index.equals(index)
    assert_allclose(scores["scores"], expected, atol=1e-12, rtol=1e-12)


def test_mmd_dependence_change():
    """Only the dependence changes, with identical marginal samples."""
    x = np.tile([-1, 1], 64)
    X = np.column_stack((x, np.r_[x[:64], -x[64:]]))
    X = np.tile(X, (1, 256))
    detector = MMDCPD(window_size=12, threshold=0.2).fit(X[:40])
    points = detector.predict(X)
    assert points["ilocs"].tolist() == [64]

    # Within a window each pair is identical or has kernel value exp(-2).
    # Across windows all pairs have kernel value exp(-1).
    scores = detector.predict_scores(X)
    assert scores.index.equals(points.index)
    assert_allclose(scores["scores"], [(1 - np.exp(-1)) ** 2])
    assert_allclose(scores["scores"], detector.transform_scores(X).iloc[[64], 0])


def test_mmd_multiple_changes():
    """Return one peak per excursion, including after a large level shift."""
    X = pd.Series(np.repeat([0, 1, 0], 20), dtype=float) + 1e12
    detector = MMDCPD(window_size=6, bandwidth=1.0)
    assert detector.fit_predict(X)["ilocs"].tolist() == [20, 40]
    assert_allclose(detector.predict_scores(X)["scores"], 2 * (1 - np.exp(-0.5)))


def test_mmd_identical_windows():
    """Identical empirical distributions have zero scores, also at threshold zero."""
    X = np.tile([0.0, 1.0], 60)
    detector = MMDCPD(window_size=20, threshold=0).fit(X)
    assert detector.predict(X).empty
    assert detector.predict_scores(X).empty
    assert (detector.transform_scores(X)["scores"].dropna() == 0).all()


def test_mmd_peak_selection():
    """Select the first maximum in a tied run strictly above the threshold."""
    X = np.array([0, 100, 0, 100])
    assert MMDCPD(window_size=1, threshold=1).fit_predict(X)["ilocs"].tolist() == [1]
    assert MMDCPD(window_size=1, threshold=2).fit_predict(X).empty


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_mmd_large_integer_offset(dtype):
    """Preserve unit differences and the full signed or unsigned range."""
    low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
    X = np.array([low, high, high, high - 1, high - 1], dtype=dtype)
    detector = MMDCPD(window_size=1)
    assert detector.fit_predict(X)["ilocs"].tolist() == [1, 3]
    assert_allclose(detector.predict_scores(X)["scores"], [2, 2 * (1 - np.exp(-0.5))])


def test_mmd_integer_bandwidth():
    """Use a large numeric bandwidth without changing the public parameter."""
    X = np.array([0.0, 1e20])
    detector = MMDCPD(window_size=1, bandwidth=10**20).fit(X)
    assert_allclose(detector.predict_scores(X)["scores"], 2 * (1 - np.exp(-0.5)))
    assert isinstance(detector.bandwidth, int)


@pytest.mark.parametrize("scale", [1e-300, 1e308])
def test_mmd_scale_invariance(scale):
    """Rescaling data and bandwidth together preserves kernel distances."""
    X = np.array([-scale, -scale, scale, scale])
    detector = MMDCPD(window_size=2, bandwidth=scale).fit(X)
    assert_allclose(detector.predict_scores(X)["scores"], 2 * (1 - np.exp(-2)))


@pytest.mark.parametrize(
    "name, value",
    [
        ("window_size", 0),
        ("window_size", 1.5),
        ("window_size", True),
        ("bandwidth", 0),
        ("bandwidth", np.inf),
        ("threshold", -1),
        ("threshold", np.nan),
        ("threshold", 2.1),
    ],
)
def test_mmd_parameters(name, value):
    """Explain invalid parameter values."""
    with pytest.raises(ValueError, match=name):
        MMDCPD(**{name: value})


def test_mmd_invalid_data():
    """The score requires two full, finite windows."""
    detector = MMDCPD(window_size=2).fit(np.arange(4))
    with pytest.raises(ValueError, match="window_size"):
        detector.predict(np.arange(3))
    with pytest.raises(ValueError, match="missing"):
        detector.predict(np.array([0, 1, np.nan, 2]))
    with pytest.raises(ValueError, match="finite"):
        detector.transform_scores(np.array([0, 1, np.inf, 2]))
