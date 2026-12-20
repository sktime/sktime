# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the Permute compositor."""

import pytest

from sktime.datasets import load_airline
from sktime.forecasting.compose import ForecastingPipeline, Permute
from sktime.forecasting.naive import NaiveForecaster
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.boxcox import BoxCoxTransformer


def _make_permute():
    """Return a Permute of a two step pipeline, permuted to the same order."""
    pipeline = ForecastingPipeline(
        [("boxcox", BoxCoxTransformer()), ("naive", NaiveForecaster())]
    )
    return Permute(pipeline, ["boxcox", "naive"])


@pytest.mark.skipif(
    not run_test_for_class(Permute),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_steps_after_fit():
    """steps_ reports the fitted steps of the wrapped estimator."""
    permuted = _make_permute().fit(load_airline(), fh=[1, 2])

    assert [name for name, _ in permuted.steps_] == ["boxcox", "naive"]

    # the reported steps are the fitted ones, not the unfitted constructor argument
    assert permuted.steps_[1][1] is permuted.estimator_.steps_[1][1]
    assert permuted.steps_[1][1].is_fitted


@pytest.mark.skipif(
    not run_test_for_class(Permute),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_steps_before_fit():
    """steps_ reports the steps of the wrapped estimator before fit."""
    permuted = _make_permute()

    assert [name for name, _ in permuted.steps_] == ["boxcox", "naive"]
