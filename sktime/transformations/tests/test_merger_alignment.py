"""Tests for aligning multivariate windows in Merger."""

import numpy as np
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.merger import Merger


@pytest.mark.skipif(not run_test_for_class(Merger), reason="run if changed")
@pytest.mark.parametrize("method", ["mean", "median"])
@pytest.mark.parametrize(
    "n_windows, horizon, stride, overlap", [(7, 8, 3, 3), (2, 11, 2, 2), (4, 4, 4, 1)]
)
def test_merger_strided_windows(method, n_windows, horizon, stride, overlap):
    """Only windows covering the same time point need separate rows."""
    X = np.random.default_rng(0).normal(size=(n_windows, 2, horizon))
    if stride < horizon:
        X[0, 1, stride] = np.nan

    # Reference layout with one row per window, shifted to its start time.
    length = (n_windows - 1) * stride + horizon
    reference = np.full((n_windows, length, 2), np.nan)
    for i in range(n_windows):
        start = i * stride
        reference[i, start : start + horizon] = X[i].T

    merger = Merger(method=method, stride=stride)
    reduce = np.nanmean if method == "mean" else np.nanmedian
    np.testing.assert_allclose(merger.fit_transform(X), reduce(reference, axis=0))

    assert merger._align_temporal(horizon, X).shape == (overlap, length, 2)


@pytest.mark.skipif(not run_test_for_class(Merger), reason="run if changed")
def test_merger_separated_windows():
    """Keep unobserved times between windows when stride exceeds window length."""
    X = np.array([[[2, 3]], [[5, 7]]])
    with pytest.warns(RuntimeWarning, match="Mean of empty slice"):
        result = Merger(method="mean", stride=4).fit_transform(X)
    np.testing.assert_allclose(result.to_numpy().ravel(), [2, 3, np.nan, np.nan, 5, 7])
