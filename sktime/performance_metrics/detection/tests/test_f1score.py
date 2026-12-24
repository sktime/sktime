"""Tests for the windowed F1 detection metric."""

import pandas as pd
import pytest

from sktime.performance_metrics.detection import WindowedF1Score
from sktime.tests.test_switch import run_test_for_class

SKIP_IF_UNCHANGED = pytest.mark.skipif(
    not run_test_for_class(WindowedF1Score),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


def _events(ilocs):
    """Make an event DataFrame with int64 ilocs."""
    return pd.DataFrame({"ilocs": ilocs}, dtype="int64")


@SKIP_IF_UNCHANGED
def test_windowed_f1_exact_matches_margin_zero():
    """Exact matches should score 1.0 under default margin=0."""
    y_true = _events([0, 5, 10])
    y_pred = _events([0, 5, 10])
    assert WindowedF1Score(margin=0).evaluate(y_true, y_pred) == 1.0
    assert WindowedF1Score().evaluate(y_true, _events([1, 6, 11])) == 0.0


@SKIP_IF_UNCHANGED
def test_windowed_f1_symmetric_margin_boundaries():
    """Predictions at true - margin and true + margin should both match."""
    y_true = _events([5])
    metric = WindowedF1Score(margin=1)
    assert metric.evaluate(y_true, _events([4])) == 1.0
    assert metric.evaluate(y_true, _events([6])) == 1.0
    assert metric.evaluate(y_true, _events([3])) == 0.0
    assert metric.evaluate(y_true, _events([7])) == 0.0


@SKIP_IF_UNCHANGED
def test_windowed_f1_no_double_matching():
    """Each prediction and true event may be matched at most once (F1 <= 1.0)."""
    metric = WindowedF1Score(margin=1)
    score = metric.evaluate(_events([5, 6]), _events([6]))
    assert score == pytest.approx(2.0 / 3.0)
    assert 0.0 <= score <= 1.0

    score_rev = metric.evaluate(_events([6]), _events([5, 6]))
    assert score_rev == pytest.approx(2.0 / 3.0)

    # Extra false positives before/between matched events are skipped cleanly
    score_fp = metric.evaluate(_events([1, 10]), _events([0, 5, 10]))
    assert score_fp == pytest.approx(0.8)


@SKIP_IF_UNCHANGED
def test_windowed_f1_edge_cases():
    """Empty event frames and duplicate timestamps should behave consistently."""
    metric = WindowedF1Score(margin=0)
    assert metric.evaluate(_events([]), _events([])) == 1.0
    assert metric.evaluate(_events([]), _events([1])) == 0.0
    assert metric.evaluate(_events([1]), _events([])) == 0.0
    assert metric.evaluate(_events([5, 5]), _events([5, 5])) == 1.0
    assert metric.evaluate(_events([5, 5]), _events([5])) == pytest.approx(2.0 / 3.0)


@SKIP_IF_UNCHANGED
@pytest.mark.parametrize("dtype", ["uint8", "uint64"])
def test_windowed_f1_unsigned_ilocs(dtype):
    """Unsigned ilocs should not underflow during margin/distance arithmetic."""
    metric = WindowedF1Score(margin=1)
    y_true = pd.DataFrame({"ilocs": [5]}, dtype=dtype)
    y_pred = pd.DataFrame({"ilocs": [4, 5]}, dtype=dtype)
    assert metric.evaluate(y_true, y_pred) == pytest.approx(2.0 / 3.0)

    # margin > true_bkpt must not underflow (true_bkpt - margin < 0)
    metric_large = WindowedF1Score(margin=5)
    y_true_low = pd.DataFrame({"ilocs": [1]}, dtype=dtype)
    y_pred_low = pd.DataFrame({"ilocs": [0, 3]}, dtype=dtype)
    assert metric_large.evaluate(y_true_low, y_pred_low) == pytest.approx(2.0 / 3.0)
