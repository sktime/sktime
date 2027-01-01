# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for CAPA affected-component output."""

import numpy as np
import pandas as pd
import pytest

from sktime.detection.capa import CAPA


@pytest.mark.parametrize("ignore_points", [False, True])
def test_capa_returns_components_for_sorted_segment_and_point_anomalies(ignore_points):
    """Component indices remain attached to each sorted anomaly interval."""
    X = pd.DataFrame(np.zeros((40, 3)), columns=["a", "b", "c"])
    X.iloc[10:15, 1] = 10.0
    X.iloc[30, 2] = 30.0
    detector = CAPA(
        segment_penalty=np.array([5.0, 20.0, 40.0]),
        point_penalty=np.array([20.0, 40.0, 80.0]),
        min_segment_length=3,
        max_segment_length=10,
        find_affected_components=True,
        ignore_point_anomalies=ignore_points,
    )
    result = detector.fit_predict(X)
    expected = [(10, 15, [1])] if ignore_points else [(10, 15, [1]), (30, 31, [2])]
    assert "icolumns" in result.columns
    assert len(result) == len(expected)
    for row, (start, end, columns) in zip(result.itertuples(), expected):
        assert row.ilocs == pd.Interval(start, end, closed="left")
        np.testing.assert_array_equal(row.icolumns, columns)


def test_capa_empty_component_result_has_consistent_columns():
    """Consumers can read component metadata even when there are no anomalies."""
    result = CAPA(find_affected_components=True).fit_predict(
        pd.DataFrame(np.zeros((10, 2)))
    )
    assert result.empty
    assert "icolumns" in result.columns


def test_capa_default_output_keeps_existing_schema():
    """Component metadata remains opt-in."""
    result = CAPA().fit_predict(pd.DataFrame(np.zeros((10, 2))))
    assert list(result.columns) == ["ilocs"]
