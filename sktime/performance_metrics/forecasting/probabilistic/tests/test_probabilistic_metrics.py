"""Tests for probabilistic performance metrics."""

import warnings

import numpy as np
import pandas as pd
import pytest

from sktime.performance_metrics.forecasting.probabilistic import (
    ConstraintViolation,
    EmpiricalCoverage,
    IntervalWidth,
    PinballLoss,
)
from sktime.split import temporal_train_test_split
from sktime.tests.test_switch import run_test_module_changed
from sktime.utils._testing.series import _make_series

warnings.filterwarnings("ignore", category=FutureWarning)

quantile_metrics = [
    PinballLoss,
]

interval_metrics = [
    ConstraintViolation,
    EmpiricalCoverage,
    IntervalWidth,
]

all_metrics = interval_metrics + quantile_metrics

alpha_s = [0.5]
alpha_m = [0.05, 0.5, 0.95]
coverage_s = 0.9
coverage_m = [0.7, 0.8, 0.9, 0.99]


@pytest.fixture
def sample_data(request):
    n_columns, coverage_or_alpha, pred_type = request.param

    y = _make_series(n_columns=n_columns)
    y_train, y_test = temporal_train_test_split(y)

    if pred_type == "interval":
        interval_pred = {}
        for col in range(n_columns):
            if n_columns == 1:
                y_vals = y_test
            else:
                y_vals = y_test.iloc[:, col]
            for coverage in np.array([coverage_or_alpha]).flatten():
                interval_pred[(col, coverage, "lower")] = (
                    y_vals * np.random.uniform(0.9, 1.1, len(y_vals)) * (1 - coverage)
                )
                interval_pred[(col, coverage, "upper")] = (
                    y_vals * np.random.uniform(0.9, 1.1, len(y_vals)) * (1 + coverage)
                )
        interval_pred = pd.DataFrame.from_dict(interval_pred)
        return y_test, interval_pred

    elif pred_type == "quantile":
        quantile_pred = {}
        for col in range(n_columns):
            if n_columns == 1:
                y_vals = y_test
            else:
                y_vals = y_test.iloc[:, col]
            for alpha in coverage_or_alpha:
                quantile_pred[(col, alpha)] = (
                    y_vals * np.random.uniform(0.9, 1.1, len(y_vals)) * (0.5 + alpha)
                )
        quantile_pred = pd.DataFrame.from_dict(quantile_pred)
        return y_test, quantile_pred

    return


# Test the parametrized fixture
@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize(
    "sample_data",
    [
        (1, alpha_s, "quantile"),
        (3, alpha_s, "quantile"),
        (1, alpha_m, "quantile"),
        (3, alpha_m, "quantile"),
        (1, coverage_s, "interval"),
        (3, coverage_s, "interval"),
        (1, coverage_m, "interval"),
        (3, coverage_m, "interval"),
    ],
    indirect=True,
)
def test_sample_data(sample_data):
    y_true, y_pred = sample_data
    assert isinstance(y_true, (pd.Series, pd.DataFrame))
    assert isinstance(y_pred, pd.DataFrame)


def helper_check_output(metric, score_average, multioutput, sample_data):
    y_true, y_pred = sample_data
    """Test output is correct class and shape for given data."""
    loss = metric.create_test_instance()
    loss.set_params(score_average=score_average, multioutput=multioutput)

    eval_loss = loss(y_true, y_pred)
    index_loss = loss.evaluate_by_index(y_true, y_pred)

    no_vars = len(y_pred.columns.get_level_values(0).unique())
    no_scores = len(y_pred.columns.get_level_values(1).unique())

    if (
        0.5 in y_pred.columns.get_level_values(1)
        and loss.get_tag("scitype:y_pred") == "pred_interval"
        and y_pred.columns.nlevels == 2
    ):
        no_scores = no_scores - 1
        no_scores = no_scores / 2  # one interval loss per two quantiles given
        if no_scores == 0:  # if only 0.5 quant, no output to interval loss
            no_vars = 0

    if score_average and multioutput == "uniform_average":
        assert isinstance(eval_loss, float)
        assert isinstance(index_loss, pd.Series)

        assert len(index_loss) == y_pred.shape[0]

    if not score_average and multioutput == "uniform_average":
        assert isinstance(eval_loss, pd.Series)
        assert isinstance(index_loss, pd.DataFrame)

        # get two quantiles from each interval so if not score averaging
        # get twice number of unique coverages
        if (
            loss.get_tag("scitype:y_pred") == "pred_quantiles"
            and y_pred.columns.nlevels == 3
        ):
            assert len(eval_loss) == 2 * no_scores
        else:
            assert len(eval_loss) == no_scores

    if not score_average and multioutput == "raw_values":
        assert isinstance(eval_loss, pd.Series)
        assert isinstance(index_loss, pd.DataFrame)

        true_len = no_vars * no_scores

        if (
            loss.get_tag("scitype:y_pred") == "pred_quantiles"
            and y_pred.columns.nlevels == 3
        ):
            assert len(eval_loss) == 2 * true_len
        else:
            assert len(eval_loss) == true_len

    if score_average and multioutput == "raw_values":
        assert isinstance(eval_loss, pd.Series)
        assert isinstance(index_loss, pd.DataFrame)

        assert len(eval_loss) == no_vars


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize(
    "sample_data",
    [
        (1, alpha_s, "quantile"),
        (3, alpha_s, "quantile"),
        (1, alpha_m, "quantile"),
        (3, alpha_m, "quantile"),
    ],
    indirect=True,
)
@pytest.mark.parametrize("metric", all_metrics)
@pytest.mark.parametrize("multioutput", ["uniform_average", "raw_values"])
@pytest.mark.parametrize("score_average", [True, False])
def test_output_quantiles(metric, score_average, multioutput, sample_data):
    helper_check_output(metric, score_average, multioutput, sample_data)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize(
    "sample_data",
    [
        (1, coverage_s, "interval"),
        (3, coverage_s, "interval"),
        (1, coverage_m, "interval"),
        (3, coverage_m, "interval"),
    ],
    indirect=True,
)
@pytest.mark.parametrize("metric", all_metrics)
@pytest.mark.parametrize("multioutput", ["uniform_average", "raw_values"])
@pytest.mark.parametrize("score_average", [True, False])
def test_output_intervals(metric, score_average, multioutput, sample_data):
    helper_check_output(metric, score_average, multioutput, sample_data)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("metric", quantile_metrics)
@pytest.mark.parametrize(
    "sample_data",
    [
        (1, alpha_s, "quantile"),
        (3, alpha_s, "quantile"),
        (1, alpha_m, "quantile"),
        (3, alpha_m, "quantile"),
    ],
    indirect=True,
)
def test_evaluate_alpha_positive(metric, sample_data):
    """Tests output when required quantile is present."""
    # 0.5 in test quantile data don't raise error.

    y_true, y_pred = sample_data

    Loss = metric.create_test_instance().set_params(alpha=0.5, score_average=False)
    res = Loss(y_true=y_true, y_pred=y_pred)
    assert len(res) == 1

    if all(x in y_pred.columns.get_level_values(1) for x in [0.5, 0.95]):
        Loss = metric.create_test_instance().set_params(
            alpha=[0.5, 0.95], score_average=False
        )
        res = Loss(y_true=y_true, y_pred=y_pred)
        assert len(res) == 2


# This test tests quantile data
@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize(
    "sample_data",
    [
        (1, alpha_s, "quantile"),
        (3, alpha_s, "quantile"),
        (1, alpha_m, "quantile"),
        (3, alpha_m, "quantile"),
    ],
    indirect=True,
)
@pytest.mark.parametrize("metric", quantile_metrics)
def test_evaluate_alpha_negative(metric, sample_data):
    """Tests whether correct error raised when required quantile not present."""
    y_true, y_pred = sample_data
    with pytest.raises(ValueError):
        # 0.3 not in test quantile data so raise error.
        Loss = metric.create_test_instance().set_params(alpha=0.3)
        res = Loss(y_true=y_true, y_pred=y_pred)  # noqa: F841


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("metric", all_metrics)
@pytest.mark.parametrize("score_average", [True, False])
def test_multioutput_weighted(metric, score_average):
    """Test output contracts for multioutput weights."""
    y_true = pd.DataFrame({"var1": [3, -0.5, 2, 7, 2], "var2": [4, 0.5, 3, 8, 3]})
    y_pred = pd.DataFrame(
        {
            ("var1", 0.05): [1.5, -1, 1, 4, 0.65],
            ("var1", 0.5): [2.5, 0, 2, 8, 1.25],
            ("var1", 0.95): [3.5, 4, 3, 12, 1.85],
            ("var2", 0.05): [2.5, 0, 2, 8, 1.25],
            ("var2", 0.5): [5.0, 1, 4, 16, 2.5],
            ("var2", 0.95): [7.5, 2, 6, 24, 3.75],
        }
    )

    weights = np.array([0.3, 0.7])

    loss = metric.create_test_instance()
    loss.set_params(score_average=score_average, multioutput=weights)

    eval_loss = loss(y_true, y_pred)

    if loss.get_tag("scitype:y_pred") == "pred_interval":
        # 1 full interval, lower = 0.05, upper = 0.95
        expected_score_ix = [0.9]
    else:
        # 3 quantile scores, 0.05, 0.5, 0.95
        expected_score_ix = [0.05, 0.5, 0.95]
    no_expected_scores = len(expected_score_ix)
    expected_timepoints = len(y_pred)

    if score_average:
        assert isinstance(eval_loss, float)
    else:
        assert isinstance(eval_loss, pd.Series)
        assert len(eval_loss) == no_expected_scores

    eval_loss_by_index = loss.evaluate_by_index(y_true, y_pred)
    assert len(eval_loss_by_index) == expected_timepoints

    if score_average:
        assert isinstance(eval_loss_by_index, pd.Series)
    else:
        assert isinstance(eval_loss_by_index, pd.DataFrame)
        assert eval_loss_by_index.shape == (expected_timepoints, no_expected_scores)
        assert eval_loss_by_index.columns.to_list() == expected_score_ix


@pytest.mark.parametrize(
    "score_average, method, expected",
    [
        (True, "evaluate", 3.75),
        (True, "evaluate_by_index", [3.25, 4.25]),
        (False, "evaluate", [1.875, 5.625]),
        (False, "evaluate_by_index", [[1.625, 4.875], [2.125, 6.375]]),
    ],
)
def test_pinball_loss_averages_with_multioutput_weights(
    score_average, method, expected
):
    """Custom weights need not sum to one to give a weighted average."""
    y_true = pd.DataFrame({"a": [2.0, 4.0], "b": [8.0, 10.0]})
    columns = pd.MultiIndex.from_product([y_true.columns, [0.25, 0.75]])
    y_pred = pd.DataFrame(0.0, index=y_true.index, columns=columns)
    loss = PinballLoss(multioutput=[2, 6], score_average=score_average)

    np.testing.assert_allclose(getattr(loss, method)(y_true, y_pred), expected)


def test_pinball_loss_rejects_zero_sum_multioutput_weights():
    """A weighted average requires a nonzero sum of weights."""
    y_true = pd.DataFrame({"a": [2.0], "b": [8.0]})
    columns = pd.MultiIndex.from_product([y_true.columns, [0.5]])
    y_pred = pd.DataFrame(0.0, index=y_true.index, columns=columns)

    with pytest.raises(ZeroDivisionError, match="Multioutput weights must sum"):
        PinballLoss(multioutput=[0, 0]).evaluate(y_true, y_pred)


def test_pinball_loss_scales_large_multioutput_weights_without_overflow():
    """Large multioutput weights with overflowing sum still normalize."""
    y_true = pd.DataFrame({"a": [2.0], "b": [6.0]})
    columns = pd.MultiIndex.from_product([y_true.columns, [0.5]])
    y_pred = pd.DataFrame(0.0, index=y_true.index, columns=columns)

    loss = PinballLoss(multioutput=[1e308, 1e308])
    np.testing.assert_allclose(loss.evaluate(y_true, y_pred), 2.0)
    np.testing.assert_allclose(loss.evaluate_by_index(y_true, y_pred), [2.0])


def test_pinball_loss_handles_min_int8_multioutput_weights():
    """Minimum signed int8 weights convert to float before abs to avoid overflow."""
    y_true = pd.DataFrame({"a": [2.0], "b": [6.0]})
    columns = pd.MultiIndex.from_product([y_true.columns, [0.5]])
    y_pred = pd.DataFrame(0.0, index=y_true.index, columns=columns)

    loss = PinballLoss(multioutput=np.array([-128, 0], dtype=np.int8))
    np.testing.assert_allclose(loss.evaluate(y_true, y_pred), 1.0)
    np.testing.assert_allclose(loss.evaluate_by_index(y_true, y_pred), [1.0])


def test_pinball_loss_rejects_canceling_multioutput_weights():
    """Canceling weights summing to zero before rescaling raise ZeroDivisionError."""
    y_true = pd.DataFrame({f"c{i}": [2.0] for i in range(6)} | {"c6": [4.0]})
    columns = pd.MultiIndex.from_product([y_true.columns, [0.5]])
    y_pred = pd.DataFrame(0.0, index=y_true.index, columns=columns)

    with pytest.raises(ZeroDivisionError, match="Multioutput weights must sum"):
        PinballLoss(multioutput=[1, 1, 1, 1, 1, 1, -6]).evaluate(y_true, y_pred)


def test_pinball_loss_handles_canceling_nonzero_weights():
    """Nearly canceling weights with a small nonzero sum still evaluate accurately."""
    y_true = pd.DataFrame({"c0": [1.0], "c1": [2.0], "c2": [1.0]})
    columns = pd.MultiIndex.from_product([y_true.columns, [0.5]])
    y_pred = pd.DataFrame(0.0, index=y_true.index, columns=columns)

    result = PinballLoss(multioutput=[3.0, -2e-16, -3.0]).evaluate(y_true, y_pred)
    assert np.isclose(result, 1.0)


def test_pinball_loss_preserves_small_weight_with_huge_companion():
    """Small weights must not underflow away when paired with huge weights."""
    y_true = pd.DataFrame({"c0": [0.0], "c1": [10e307]})
    columns = pd.MultiIndex.from_product([y_true.columns, [0.5]])
    y_pred = pd.DataFrame(0.0, index=y_true.index, columns=columns)

    result = PinballLoss(multioutput=[1e308, 1e-20]).evaluate(y_true, y_pred)
    assert np.isclose(result, 5e-21, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "y_true_val, multioutput, expected",
    [
        (1.7e308, [1.0, -0.6], np.inf),
        (1.7e308, [1.0, -1.2], -np.inf),
    ],
)
def test_pinball_loss_overflowing_exact_quotient_returns_signed_inf(
    y_true_val, multioutput, expected
):
    """Exact fallback converts overflowing rational quotients to signed infinity."""
    y_true = pd.DataFrame({"c0": [y_true_val], "c1": [0.0]})
    columns = pd.MultiIndex.from_product([y_true.columns, [0.5]])
    y_pred = pd.DataFrame(0.0, index=y_true.index, columns=columns)

    metric = PinballLoss(multioutput=multioutput)
    assert metric.evaluate(y_true, y_pred) == expected
    assert metric.evaluate_by_index(y_true, y_pred).iloc[0] == expected


@pytest.mark.parametrize("score_average", [True, False])
def test_pinball_loss_handles_subnormal_weight_sum(score_average):
    """Exact-canceling companions with a subnormal remainder avoid inf normalization."""
    y_true = pd.DataFrame({"c0": [2.0], "c1": [2.0], "c2": [4.0]})
    columns = pd.MultiIndex.from_product([y_true.columns, [0.5]])
    y_pred = pd.DataFrame(0.0, index=y_true.index, columns=columns)

    result = PinballLoss(
        multioutput=[1.0, -1.0, 5e-324], score_average=score_average
    ).evaluate(y_true, y_pred)
    if score_average:
        assert np.isclose(result, 2.0)
    else:
        assert np.isclose(result[0.5], 2.0)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize(
    "y_true_vals, lower_vals, upper_vals",
    [
        ([2.0], [2.0], [3.0]),  # True value equals lower boundary
        ([3.0], [2.0], [3.0]),  # True value equals upper boundary
        ([2.0, 3.0], [2.0, 2.0], [3.0, 3.0]),  # Both boundaries
    ],
)
def test_empirical_coverage_boundary_equality(y_true_vals, lower_vals, upper_vals):
    """Test EmpiricalCoverage when true values equal interval boundaries.

    This test ensures that when a true value equals the lower or upper
    boundary of a prediction interval, it is correctly counted as covered
    (i.e., uses non-strict inequalities).
    """
    y_true = pd.Series(y_true_vals)
    y_pred = pd.DataFrame(
        {
            ("var1", 0.8, "lower"): lower_vals,
            ("var1", 0.8, "upper"): upper_vals,
        }
    )

    metric = EmpiricalCoverage()
    coverage = metric(y_true, y_pred)

    assert coverage == 1.0, (
        f"Expected coverage 1.0 but got {coverage}. "
        "True values on interval boundaries should be counted as covered."
    )
