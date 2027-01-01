# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for per-variable CAPA penalty calibration."""

import numpy as np
import pandas as pd
import pytest

from sktime.detection._anomaly_scores._from_cost import Saving
from sktime.detection._anomaly_scores._l2_saving import L2Saving
from sktime.detection._compose import PenalisedScore
from sktime.detection._penalties import (
    make_linear_chi2_penalty,
    make_nonlinear_chi2_penalty,
)
from sktime.detection.capa import (
    CAPA,
    _make_linear_chi2_penalty,
    _make_nonlinear_chi2_penalty,
)
from sktime.detection.costs import GaussianCost


@pytest.mark.parametrize("p", [1, 2, 5])
@pytest.mark.parametrize(
    "score,parameters", [(L2Saving(), 1), (Saving(GaussianCost(param=(0.0, 1.0))), 2)]
)
@pytest.mark.parametrize(
    "callback,factory",
    [
        (_make_linear_chi2_penalty, make_linear_chi2_penalty),
        (_make_nonlinear_chi2_penalty, make_nonlinear_chi2_penalty),
    ],
)
def test_capa_callbacks_pass_per_variable_model_size(
    p, score, parameters, callback, factory
):
    """The penalty factory already accounts for the number of variables."""
    np.testing.assert_allclose(callback(score, 100, p), factory(parameters, 100, p))


def test_default_point_penalty_matches_explicit_per_variable_calibration():
    """Exercise CAPA's actual point scorer against the documented factory."""
    X = np.zeros((30, 3))
    X[15] = [4.0, 6.0, 2.0]
    detector = CAPA()
    expected_penalty = make_linear_chi2_penalty(1, len(X), X.shape[1])
    expected = PenalisedScore(L2Saving(), penalty=expected_penalty).evaluate(
        X, [[15, 16]]
    )
    actual = detector._point_penalised_saving.evaluate(X, [[15, 16]])
    np.testing.assert_allclose(actual, expected)


def test_capa_default_and_explicit_point_penalties_detect_same_anomaly():
    """A real point anomaly must not disappear under the default calibration."""
    X = pd.DataFrame(np.zeros((30, 3)))
    X.iloc[15, 0] = np.sqrt(27.0)
    penalty = make_linear_chi2_penalty(1, len(X), X.shape[1])
    expected = CAPA(
        segment_penalty=1000.0, point_penalty=penalty, max_segment_length=10
    ).fit_predict(X)
    actual = CAPA(segment_penalty=1000.0, max_segment_length=10).fit_predict(X)
    assert list(expected["ilocs"]) == [pd.Interval(15, 16, closed="left")]
    pd.testing.assert_frame_equal(actual, expected)
