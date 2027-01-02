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


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("metric_cls", [EmpiricalCoverage, ConstraintViolation])
@pytest.mark.parametrize("score_average", [True, False])
def test_multivariate_interval_metrics_align_variables(metric_cls, score_average):
    """Multivariate EmpiricalCoverage and ConstraintViolation align y_true per variable.

    Regression test for np.tile repeating the entire variable axis instead of
    repeating each variable across its coverage scores.
    """
    y_true = pd.DataFrame(
        {
            "v0": [0.0, 1.0, 2.0, 3.0],
            "v1": [100.0, 101.0, 102.0, 103.0],
            "v2": [-100.0, -99.0, -98.0, -97.0],
        }
    )
    cols = pd.MultiIndex.from_tuples(
        [
            ("v0", 0.5, "lower"),
            ("v0", 0.5, "upper"),
            ("v0", 0.9, "lower"),
            ("v0", 0.9, "upper"),
            ("v1", 0.5, "lower"),
            ("v1", 0.5, "upper"),
            ("v1", 0.9, "lower"),
            ("v1", 0.9, "upper"),
            ("v2", 0.5, "lower"),
            ("v2", 0.5, "upper"),
            ("v2", 0.9, "lower"),
            ("v2", 0.9, "upper"),
        ]
    )
    vals = np.column_stack(
        [
            y_true["v0"] - 1.0,
            y_true["v0"] + 1.0,
            y_true["v0"] - 2.0,
            y_true["v0"] + 2.0,
            y_true["v1"] - 1.0,
            y_true["v1"] + 1.0,
            y_true["v1"] - 2.0,
            y_true["v1"] + 2.0,
            y_true["v2"] - 1.0,
            y_true["v2"] + 1.0,
            y_true["v2"] - 2.0,
            y_true["v2"] + 2.0,
        ]
    )
    y_pred = pd.DataFrame(vals, index=y_true.index, columns=cols)

    metric = metric_cls(score_average=score_average)
    ev = metric(y_true, y_pred)
    ix = metric.evaluate_by_index(y_true, y_pred)

    if metric_cls is EmpiricalCoverage:
        if score_average:
            assert np.isclose(ev, 1.0)
        else:
            np.testing.assert_allclose(ev.to_numpy(), [1.0, 1.0])
        np.testing.assert_allclose(ix.to_numpy(), 1.0)
    else:
        if score_average:
            assert np.isclose(ev, 0.0)
        else:
            np.testing.assert_allclose(ev.to_numpy(), [0.0, 0.0])
        np.testing.assert_allclose(ix.to_numpy(), 0.0)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize(
    "metric_cls", [EmpiricalCoverage, IntervalWidth, ConstraintViolation]
)
def test_interval_metrics_evaluate_by_index_series_y_true(metric_cls):
    """_evaluate_by_index handles 1D pd.Series y_true without reshape AttributeError."""
    y_true = pd.Series([1.0, 2.0, 3.0])
    y_pred = pd.DataFrame(
        {
            ("v0", 0.9, "lower"): [0.5, 1.5, 2.5],
            ("v0", 0.9, "upper"): [1.5, 2.5, 3.5],
        }
    )
    metric = metric_cls()
    _, y_p, mo = metric._check_ys(y_true, y_pred, "uniform_average")
    res = metric._evaluate_by_index(y_true, y_p, mo)
    assert res.shape == (3, 1)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_zero_width_interval_warns_via_warnings_module():
    """Dropping 0-width intervals emits a UserWarning and does not mutate input."""
    y_true = pd.DataFrame({"v0": [1.0, 2.0], "v1": [3.0, 4.0]})
    cols = pd.MultiIndex.from_tuples([("v0", 0.0), ("v1", 0.0)])
    y_pred = pd.DataFrame([[1.0, 3.0], [2.0, 4.0]], columns=cols)
    y_pred_orig = y_pred.copy()
    with pytest.warns(UserWarning, match="Dropping 0 width interval"):
        PinballLoss()(y_true, y_pred)
    pd.testing.assert_frame_equal(y_pred, y_pred_orig)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_probabilistic_metrics_nan_skip_and_integer_dtypes():
    """Verify skip-NaN semantics and integer promotion across probabilistic metrics."""
    # Scalar aggregation and reshape mean skip NaN (all-NaN stays NaN)
    y_t = pd.DataFrame({"v0": [1.0, 1.0]})
    cols = pd.MultiIndex.from_tuples([("v0", 0.1), ("v0", 0.9)])
    y_p = pd.DataFrame([[np.nan, 0.0], [np.nan, 0.0]], columns=cols)
    assert np.isclose(PinballLoss()(y_t, y_p), 0.9)

    y_t2 = pd.DataFrame({"v0": [1.0], "v1": [1.0]})
    cols2 = pd.MultiIndex.from_tuples([("v0", 0.5), ("v1", 0.5)])
    y_p2 = pd.DataFrame([[np.nan, 0.0]], columns=cols2)
    res_idx = PinballLoss(score_average=False).evaluate_by_index(y_t2, y_p2)
    np.testing.assert_allclose(res_idx.to_numpy(), [[0.5]])
    res_idx_avg = PinballLoss(score_average=True).evaluate_by_index(y_t2, y_p2)
    np.testing.assert_allclose(res_idx_avg.to_numpy(), [0.5])

    # Partial NaN in _evaluate matches pandas mean; all-NaN column returns NaN
    cols_q = pd.MultiIndex.from_tuples([("v0", 0.5), ("v0", 0.9)])
    y_p_q = pd.DataFrame([[np.nan, np.nan], [0.0, np.nan]], columns=cols_q)
    ev_q = PinballLoss(score_average=False, multioutput="raw_values")(y_t, y_p_q)
    np.testing.assert_allclose(ev_q.to_numpy(), [0.5, np.nan], equal_nan=True)

    cols_iw = pd.MultiIndex.from_tuples([("v0", 0.9, "lower"), ("v0", 0.9, "upper")])
    y_p_iw_nan = pd.DataFrame([[np.nan, 2.0], [0.0, 2.0]], columns=cols_iw)
    assert np.isclose(IntervalWidth()(y_t, y_p_iw_nan), 2.0)
    assert np.isclose(ConstraintViolation()(y_t, y_p_iw_nan), 0.0)

    y_t_out = pd.DataFrame({"v0": [10.0, 10.0]})
    y_p_out_nan = pd.DataFrame([[np.nan, 2.0], [0.0, 2.0]], columns=cols_iw)
    assert np.isclose(ConstraintViolation()(y_t_out, y_p_out_nan), 8.0)

    # Narrow integer IntervalWidth does not overflow accumulator
    y_p_i8 = pd.DataFrame(
        {
            ("v0", 0.9, "lower"): np.array([0, 0], dtype=np.int8),
            ("v0", 0.9, "upper"): np.array([100, 100], dtype=np.int8),
        },
        columns=cols_iw,
    )
    assert np.isclose(IntervalWidth()(y_t, y_p_i8), 100.0)

    # All-integer and unsigned integer inputs work in ConstraintViolation
    y_t_i64 = pd.DataFrame({"v0": np.array([1, 2], dtype=np.int64)})
    y_p_i64 = pd.DataFrame(
        {
            ("v0", 0.9, "lower"): np.array([0, 1], dtype=np.int64),
            ("v0", 0.9, "upper"): np.array([2, 3], dtype=np.int64),
        },
        columns=cols_iw,
    )
    assert np.isclose(ConstraintViolation()(y_t_i64, y_p_i64), 0.0)
    np.testing.assert_allclose(
        ConstraintViolation().evaluate_by_index(y_t_i64, y_p_i64).to_numpy(), 0.0
    )

    y_t_u8 = pd.DataFrame({"v0": np.array([0, 5], dtype=np.uint8)})
    y_p_u8 = pd.DataFrame(
        {
            ("v0", 0.9, "lower"): np.array([2, 1], dtype=np.uint8),
            ("v0", 0.9, "upper"): np.array([4, 3], dtype=np.uint8),
        },
        columns=cols_iw,
    )
    assert np.isclose(ConstraintViolation()(y_t_u8, y_p_u8), 2.0)
    np.testing.assert_allclose(
        ConstraintViolation().evaluate_by_index(y_t_u8, y_p_u8).to_numpy(),
        [[2.0], [1.0]],
    )
