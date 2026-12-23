# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the Permute compositor."""

import pytest
from sklearn.linear_model import Ridge

from sktime.datasets import load_airline
from sktime.forecasting.compose import (
    ForecastingPipeline,
    Permute,
    RecursiveTabularRegressionForecaster,
)
from sktime.forecasting.naive import NaiveForecaster
from sktime.tests.test_switch import run_test_for_class


def _make_permute():
    """Return a Permute of a two step pipeline, permuted to the same order."""
    from sktime.transformations.boxcox import BoxCoxTransformer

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


def _make_permute_of_tabular_reducer():
    """Return a Permute of a reducer that sets its fitted attribute to None."""
    from sktime.transformations.summarize import WindowSummarizer

    # window_length has to be None when transformers are passed, see the reducer
    forecaster = RecursiveTabularRegressionForecaster(
        estimator=Ridge(),
        window_length=None,
        transformers=[WindowSummarizer(lag_feature={"lag": [1, 2]})],
        pooling="global",
    )
    return Permute(forecaster, permutation=None, steps_arg="transformers")


@pytest.mark.skipif(
    not run_test_for_class(Permute),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_steps_before_fit_with_none_fitted_attribute():
    """A fitted attribute that is None in __init__ does not hide the steps."""
    permuted = _make_permute_of_tabular_reducer()

    # the wrapped estimator has transformers_ and it is None, so existence is not
    # enough to decide that the fitted attribute holds the steps
    assert permuted.estimator_.transformers_ is None

    assert permuted.steps_ == permuted.estimator_.transformers
    assert permuted._steps == permuted.estimator_.transformers
    assert permuted.steps_[0] is not None


@pytest.mark.skipif(
    not run_test_for_class(Permute),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_steps_after_fit_with_none_initial_fitted_attribute():
    """Once fitted, the fitted transformers are reported, not the constructor ones."""
    permuted = _make_permute_of_tabular_reducer().fit(load_airline(), fh=[1, 2])

    assert permuted.estimator_.transformers_ is not None
    assert permuted.steps_ is permuted.estimator_.transformers_
    assert permuted.steps_ is not permuted.estimator.transformers
    assert permuted.steps_[0] is not None
