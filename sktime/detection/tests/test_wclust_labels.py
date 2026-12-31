"""Tests for non-overlapping WindowSegmenter labels."""

import numpy as np
import pandas as pd
import pytest

from sktime.detection.wclust import _finalLabels


@pytest.mark.parametrize("dtype", [np.int32, np.uint8])
@pytest.mark.parametrize(
    "labels, window_size, expected",
    [
        ([2, 7], 1, [2, 7]),
        ([2, 7], 2, [2, 2, 7, 7]),
        ([2, 7], 3, [2, 2, 2, 7]),
        ([7], 10, [7, 7]),
    ],
)
def test_final_labels(labels, window_size, expected, dtype):
    """Repeat each label only for time points present in the series."""
    X = pd.DataFrame(index=range(len(expected)))
    actual = _finalLabels(np.array(labels, dtype=dtype), window_size, X)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == dtype
