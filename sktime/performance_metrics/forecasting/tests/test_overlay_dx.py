#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for OverlayDX metric."""

import numpy as np
import pandas as pd
import pytest

from sktime.performance_metrics.forecasting import OverlayDX, overlay_dx_score


def test_overlay_dx_perfect_prediction():
    """Test OverlayDX with perfect predictions."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    metric = OverlayDX()
    score = metric(y_true, y_pred)

    # Perfect predictions should give a high score (close to 100)
    assert score > 90.0, f"Expected score > 90 for perfect predictions, got {score}"


def test_overlay_dx_poor_prediction():
    """Test OverlayDX with poor predictions."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([10.0, 20.0, 30.0, 40.0, 50.0])

    metric = OverlayDX()
    score = metric(y_true, y_pred)

    # Poor predictions should give a low score
    assert score < 50.0, f"Expected score < 50 for poor predictions, got {score}"


def test_overlay_dx_functional_interface():
    """Test the functional interface overlay_dx_score."""
    y_true = np.array([3.0, -0.5, 2.0, 7.0, 2.0])
    y_pred = np.array([2.5, 0.0, 2.0, 8.0, 1.25])

    score = overlay_dx_score(y_true, y_pred)

    # Should return a numeric score
    assert isinstance(score, (int, float, np.number))
    assert 0.0 <= score <= 100.0


def test_overlay_dx_multivariate():
    """Test OverlayDX with multivariate data."""
    y_true = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y_pred = np.array([[1.1, 2.1], [2.9, 4.1], [5.1, 5.9]])

    metric = OverlayDX(multioutput="uniform_average")
    score = metric(y_true, y_pred)

    assert isinstance(score, (int, float, np.number))
    assert 0.0 <= score <= 100.0


def test_overlay_dx_multivariate_raw_values():
    """Test OverlayDX with multivariate data returning raw values."""
    y_true = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y_pred = np.array([[1.1, 2.1], [2.9, 4.1], [5.1, 5.9]])

    metric = OverlayDX(multioutput="raw_values")
    scores = metric(y_true, y_pred)

    # Should return scores for each output
    assert len(scores) == 2
    assert all(0.0 <= s <= 100.0 for s in scores)


def test_overlay_dx_with_pandas():
    """Test OverlayDX with pandas Series."""
    y_true = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = pd.Series([1.1, 2.1, 2.9, 4.1, 4.9])

    metric = OverlayDX()
    score = metric(y_true, y_pred)

    assert isinstance(score, (int, float, np.number))
    assert 0.0 <= score <= 100.0


def test_overlay_dx_parameters():
    """Test OverlayDX with custom parameters."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.1, 2.9, 4.1, 4.9])

    # Test with custom tolerance range
    metric = OverlayDX(min_percentage=0.5, max_percentage=50.0, step=0.5)
    score = metric(y_true, y_pred)

    assert isinstance(score, (int, float, np.number))
    assert 0.0 <= score <= 100.0


def test_overlay_dx_greater_is_better():
    """Test that OverlayDX has greater_is_better=True."""
    metric = OverlayDX()
    assert metric.greater_is_better is True


def test_overlay_dx_zero_range():
    """Test OverlayDX with constant values (zero range)."""
    y_true = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
    y_pred = np.array([5.0, 5.0, 5.0, 5.0, 5.0])

    metric = OverlayDX()
    score = metric(y_true, y_pred)

    # Should handle zero range gracefully
    assert isinstance(score, (int, float, np.number))


def test_overlay_dx_negative_values():
    """Test OverlayDX with negative values."""
    y_true = np.array([-5.0, -3.0, -1.0, 1.0, 3.0])
    y_pred = np.array([-4.8, -3.2, -0.9, 1.1, 2.9])

    metric = OverlayDX()
    score = metric(y_true, y_pred)

    assert isinstance(score, (int, float, np.number))
    assert 0.0 <= score <= 100.0


@pytest.mark.parametrize("multioutput", ["uniform_average", "raw_values"])
def test_overlay_dx_multioutput_parameter(multioutput):
    """Test OverlayDX with different multioutput settings."""
    y_true = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y_pred = np.array([[1.1, 2.1], [2.9, 4.1], [5.1, 5.9]])

    metric = OverlayDX(multioutput=multioutput)
    result = metric(y_true, y_pred)

    if multioutput == "uniform_average":
        assert isinstance(result, (int, float, np.number))
    else:  # raw_values
        assert len(result) == 2


def test_overlay_dx_weighted_multioutput():
    """Test OverlayDX with weighted multioutput."""
    y_true = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y_pred = np.array([[1.1, 2.1], [2.9, 4.1], [5.1, 5.9]])

    weights = [0.3, 0.7]
    metric = OverlayDX(multioutput=weights)
    score = metric(y_true, y_pred)

    assert isinstance(score, (int, float, np.number))
    assert 0.0 <= score <= 100.0


def test_overlay_dx_int8_does_not_overflow():
    """Test int8 inputs convert to float without overflowing range or differences."""
    y_true = np.array([-100, 100], dtype=np.int8)
    y_pred = np.array([-99, 99], dtype=np.int8)

    score = overlay_dx_score(y_true, y_pred)
    assert np.isclose(score, 99.64965, atol=1e-4)

    by_index = OverlayDX().evaluate_by_index(y_true, y_pred)
    assert np.allclose(by_index.values, [99.64965, 99.64965], atol=1e-4)


def test_overlay_dx_by_index_uses_configured_tolerance_grid():
    """Test evaluate_by_index honors min_percentage, max_percentage, and step."""
    y_true = np.array([0.0, 1.0])
    y_pred = np.array([0.75, 1.75])

    metric = OverlayDX(max_percentage=50.0)
    assert metric(y_true, y_pred) == 0.0
    by_index = metric.evaluate_by_index(y_true, y_pred)
    assert np.allclose(by_index.values, [0.0, 0.0])


def test_overlay_dx_nan_raises():
    """Test NaN values in y_true or y_pred raise ValueError."""
    y_valid = np.array([1.0, 2.0, 3.0])
    y_nan = np.array([1.0, np.nan, 3.0])

    with pytest.raises(ValueError, match="NaN"):
        overlay_dx_score(y_nan, y_valid)

    with pytest.raises(ValueError, match="NaN"):
        overlay_dx_score(y_valid, y_nan)

    with pytest.raises(ValueError, match="NaN"):
        OverlayDX().evaluate_by_index(y_nan, y_valid)


@pytest.mark.parametrize("step", [0.6, 30.0])
def test_overlay_dx_threshold_grid_stays_within_bounds(step):
    """Test non-divisible steps clamp cleanly to max_percentage."""
    y_true = np.array([0.0, 1.0])
    y_pred = np.array([0.0, 1.0])
    score = overlay_dx_score(y_true, y_pred, step=step)
    assert np.isclose(score, 100.0)


@pytest.mark.parametrize("bounds", [(50.0, 50.0), (100.0, 50.0)])
def test_overlay_dx_invalid_bounds_raises(bounds):
    """Test empty or reversed percentage intervals raise ValueError."""
    min_pct, max_pct = bounds
    with pytest.raises(ValueError, match="min_percentage"):
        overlay_dx_score(
            np.array([0.0, 1.0]),
            np.array([0.0, 1.0]),
            min_percentage=min_pct,
            max_percentage=max_pct,
        )


def test_overlay_dx_sample_weight_and_multioutput_variants():
    """Test sample_weight, ndarray/tuple multioutput, and list inputs."""
    y_true = np.array([0.0, 1.0])
    y_pred = np.array([0.0, 3.0])
    w = [1.0, 0.0]

    assert np.isclose(overlay_dx_score(y_true, y_pred, sample_weight=w), 100.0)
    assert np.isclose(OverlayDX(sample_weight=w)(y_true, y_pred), 100.0)
    assert np.isclose(OverlayDX()(y_true, y_pred, sample_weight=w), 100.0)

    by_idx_ctor = OverlayDX(sample_weight=[0.0, 1.0]).evaluate_by_index(y_true, y_pred)
    by_idx_call = OverlayDX().evaluate_by_index(
        y_true, y_pred, sample_weight=[0.0, 1.0]
    )
    assert np.allclose(by_idx_ctor.values, by_idx_call.values)

    y_true_mv = np.array([[0.0, 0.0], [1.0, 1.0]])
    y_pred_mv = np.array([[0.0, 0.0], [1.0, 3.0]])
    s_list = overlay_dx_score(y_true_mv, y_pred_mv, multioutput=[1.0, 3.0])
    s_tuple = overlay_dx_score(y_true_mv, y_pred_mv, multioutput=(1.0, 3.0))
    s_array = overlay_dx_score(y_true_mv, y_pred_mv, multioutput=np.array([1.0, 3.0]))
    assert np.isclose(s_list, s_tuple)
    assert np.isclose(s_list, s_array)

    assert np.isclose(overlay_dx_score([0.0, 1.0], [0.0, 1.0]), 100.0)
    assert np.isclose(overlay_dx_score((0.0, 1.0), (0.0, 1.0)), 100.0)

    by_idx_weighted = OverlayDX(multioutput=[1.0, 3.0]).evaluate_by_index(
        y_true_mv, y_pred_mv
    )
    assert np.allclose(by_idx_weighted.values, [100.0, 25.0])
    assert np.isclose(by_idx_weighted.mean(), s_list)


def test_overlay_dx_near_max_threshold_appends_exact_max():
    """Test near-max grid still appends max_percentage without isclose skipping."""
    y_true = np.array([0.0, 1.0])
    y_pred = np.array([0.0, 1.0])
    score = overlay_dx_score(
        y_true, y_pred, min_percentage=99.9995, max_percentage=100.0, step=1.0
    )
    assert np.isclose(score, 100.0)
