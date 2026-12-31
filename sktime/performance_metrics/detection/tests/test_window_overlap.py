"""Regression tests for event window weighting."""

import numpy as np
import pandas as pd
import pytest

from sktime.performance_metrics.detection import TimeSeriesAUPRC
from sktime.performance_metrics.detection.utils import _ts_precision_and_recall


@pytest.mark.parametrize("integration", ["riemann", "trapezoid"])
def test_auprc_trailing_windows(integration):
    """Reversing a symmetric timeline should preserve its area."""
    events = pd.DataFrame({"ilocs": [0, 2, 4]})
    metric = TimeSeriesAUPRC(integration=integration)
    first = metric(events, pd.DataFrame({"ilocs": [0]}))
    last = metric(events, pd.DataFrame({"ilocs": [4]}))
    assert first == pytest.approx(last)


@pytest.mark.parametrize("weighted, expected", [(True, 0.25), (False, 1 / 3)])
def test_precision_recall_trailing_windows(weighted, expected):
    """Count every unmatched window, including those after the last hit."""
    events = np.array([1, 0, 1, 0, 1, 1])
    single = np.array([1, 0, 0, 0, 0, 0])
    for actual, predicted, result in [
        (events, single, (1, expected)),
        (single, events, (expected, 1)),
    ]:
        scores = _ts_precision_and_recall(
            actual, predicted, weighted_precision=weighted
        )
        assert scores == pytest.approx(result)
