"""Tests for time-series precision and recall."""

import numpy as np
import pytest

from sktime.performance_metrics.detection.utils import _ts_precision_and_recall


@pytest.mark.parametrize(
    "anomalies, predictions, expected",
    [
        ([1, 0, 0, 0, 1, 0, 1, 1], [1, 0, 1, 0, 0, 0, 0, 0], (0.5, 0.25)),
        ([1, 0, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 1, 0, 1, 1], (0.25, 0.5)),
        ([1, 0, 1, 1, 1], [1, 0, 1, 0, 0], (1.0, 0.5)),
    ],
)
def test_weighted_precision_recall_counts_unmatched_windows(
    anomalies, predictions, expected
):
    """Include all window lengths when normalizing weighted overlap."""
    actual = _ts_precision_and_recall(
        np.array(anomalies), np.array(predictions), weighted_precision=True
    )

    assert actual == pytest.approx(expected)
