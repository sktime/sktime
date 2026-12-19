# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Integer inputs must not overflow or wrap in absolute and squared error metrics."""

import numpy as np

from sktime.performance_metrics.forecasting import (
    MeanAbsoluteError,
    MedianSquaredError,
    mean_absolute_error,
    median_squared_error,
)


def test_mean_absolute_error_uint8_does_not_wrap():
    """MeanAbsoluteError must not wrap on unsigned integer subtraction."""
    y_true = np.zeros(3, dtype=np.uint8)
    near = np.full(3, 2, dtype=np.uint8)
    far = np.full(3, 255, dtype=np.uint8)
    assert MeanAbsoluteError()(y_true, near) == 2.0
    assert MeanAbsoluteError()(y_true, far) == 255.0
    assert mean_absolute_error(y_true, far) == 255.0
    assert (MeanAbsoluteError().evaluate_by_index(y_true, far) == 255.0).all()


def test_median_squared_error_int16_does_not_overflow():
    """MedianSquaredError must not overflow when squaring integer differences."""
    y_true = np.full(3, 200, dtype=np.int16)
    near = np.full(3, 199, dtype=np.int16)
    far = np.zeros(3, dtype=np.int16)
    assert MedianSquaredError()(y_true, near) == 1.0
    assert MedianSquaredError()(y_true, far) == 40000.0
    assert median_squared_error(y_true, far) == 40000.0
    assert (MedianSquaredError().evaluate_by_index(y_true, far) == 40000.0).all()
