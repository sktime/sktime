import numpy as np
import pytest

from sktime.classification.interval_based import RandomIntervalSpectralEnsemble


@pytest.mark.parametrize("random_state", [0, 1])
def test_rise_full_series_interval(random_state):
    """RISE can fit when the minimum interval spans the entire series."""
    X = np.random.RandomState(42).normal(size=(8, 1, 16))
    y = np.array([0, 1] * 4)
    clf = RandomIntervalSpectralEnsemble(
        n_estimators=2, min_interval=16, random_state=random_state
    )
    clf.fit(X, y)
    np.testing.assert_array_equal(clf.intervals_, [[0, 16], [0, 16]])
    assert clf.predict(X).shape == y.shape
