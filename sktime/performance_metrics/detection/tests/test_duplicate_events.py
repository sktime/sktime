"""Regression tests for duplicate ground-truth event positions."""

import pandas as pd
import pytest

from sktime.performance_metrics.detection import (
    DirectedChamfer,
    DirectedHausdorff,
)


@pytest.mark.parametrize("metric", [DirectedChamfer(), DirectedHausdorff()])
@pytest.mark.parametrize(
    "true_events, predicted_events, expected",
    [
        ([1, 1, 9], [9], 0.0),
        ([1, 1, 9], [8], 1.0),
        ([2, 2, 2, 10], [10], 0.0),
        ([1, 5, 5, 9], [9], 0.0),
        ([1, 9], [9], 0.0),
    ],
)
def test_duplicate_ground_truth_events(metric, true_events, predicted_events, expected):
    """Check that duplicate events do not prevent nearest-point matching."""
    y_true = pd.DataFrame({"ilocs": true_events})
    y_pred = pd.DataFrame({"ilocs": predicted_events})

    assert metric.evaluate(y_true, y_pred) == expected
