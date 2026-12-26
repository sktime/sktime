"""Tests for the PyOD detector adapter."""

import numpy as np
import pandas as pd
import pytest

from sktime.detection.adapters import PyODDetector
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(PyODDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("container", ["DataFrame", "Series", "DatetimeIndex"])
def test_pyod_detector_returns_anomaly_locations(container):
    """Test that anomalies are reported at their location, not always at iloc 1."""
    from pyod.models.knn import KNN

    outliers = [20, 50]
    values = np.random.default_rng(42).normal(size=100)
    values[outliers] = 15
    X = pd.Series(values)
    if container == "DataFrame":
        X = X.to_frame()
    elif container == "DatetimeIndex":
        X.index = pd.date_range("2020-01-01", periods=len(X), freq="D")

    detector = PyODDetector(KNN(contamination=0.02))

    y_pred = detector.fit_predict(X)
    assert y_pred["ilocs"].tolist() == outliers

    y_dense = detector.transform(X)
    assert np.flatnonzero(y_dense["labels"]).tolist() == outliers

    # locations are relative to the data passed to predict
    y_pred_new = detector.predict(X.iloc[15:60])
    assert y_pred_new["ilocs"].tolist() == [5, 35]


@pytest.mark.skipif(
    not run_test_for_class(PyODDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_pyod_detector_no_anomalies():
    """Test that no locations are returned if there are no anomalies."""
    from pyod.models.knn import KNN

    values = np.random.default_rng(42).normal(size=100)
    values[[20, 50]] = 15
    X = pd.DataFrame(values)
    detector = PyODDetector(KNN(contamination=0.02)).fit(X)

    y_pred = detector.predict(X.iloc[21:50])
    assert y_pred["ilocs"].tolist() == []
