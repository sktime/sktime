"""Regression test for StatThresholdAnomaliser column names."""

import pandas as pd

from sktime.detection.moving_window import MovingWindow
from sktime.detection.stat_threshold import StatThresholdAnomaliser


def test_labels_column_name():
    """Test that an input column named labels does not cause a collision."""
    X = pd.DataFrame({"sensor": [0.0] * 40 + [10.0] * 20 + [0.0] * 40})
    X_labels = X.rename(columns={"sensor": "labels"})

    detector = StatThresholdAnomaliser(MovingWindow(bandwidth=5))
    expected = detector.fit_predict(X)
    actual = detector.clone().fit_predict(X_labels)

    pd.testing.assert_frame_equal(actual, expected)
