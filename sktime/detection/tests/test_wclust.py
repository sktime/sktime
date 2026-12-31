"""Tests for window clustering segmentation."""

import pandas as pd
from sklearn.cluster import KMeans

from sktime.detection.wclust import WindowSegmenter


def test_window_segmenter_predict_with_datetime_index():
    """WindowSegmenter should support series with a DatetimeIndex."""
    X = pd.Series(
        range(10),
        index=pd.date_range("2020-01-01", periods=10, freq="D"),
        name="value",
    )
    segmenter = WindowSegmenter(
        clusterer=KMeans(n_clusters=2, random_state=0, n_init=10),
        window_size=2,
    )

    segmenter.fit(X)
    y_pred = segmenter.predict_segments(X)

    assert isinstance(y_pred, pd.DataFrame)
    assert y_pred["ilocs"].iloc[-1].right == len(X)
