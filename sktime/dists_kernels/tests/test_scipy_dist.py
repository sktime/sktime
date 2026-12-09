"""Tests for scipy interface."""

import numpy as np
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.dists_kernels.scipy_dist import ScipyDist
from sktime.tests.test_switch import run_test_for_class
from sktime.utils._testing.panel import make_transformer_problem


@pytest.fixture
def X1():
    return make_transformer_problem(
        n_instances=5,
        n_columns=5,
        n_timepoints=5,
        random_state=1,
        return_numpy=True,
        panel=False,
    )


@pytest.fixture
def X2():
    return make_transformer_problem(
        n_instances=5,
        n_columns=5,
        n_timepoints=5,
        random_state=2,
        return_numpy=True,
        panel=False,
    )


@pytest.fixture
def X1_df():
    return make_transformer_problem(
        n_instances=5,
        n_columns=5,
        n_timepoints=5,
        random_state=1,
        return_numpy=False,
        panel=False,
    )


@pytest.fixture
def X2_df():
    return make_transformer_problem(
        n_instances=5,
        n_columns=5,
        n_timepoints=5,
        random_state=2,
        return_numpy=False,
        panel=False,
    )


# potential parameters
METRIC_VALUES = [
    "braycurtis",
    "canberra",
    "chebyshev",
    "cityblock",
    "correlation",
    "cosine",
    "dice",
    "euclidean",
    "hamming",
    "jaccard",
    "jensenshannon",
    "mahalanobis",
    "matching",
    "minkowski",
    "rogerstanimoto",
    "russellrao",
    "seuclidean",
    "sokalsneath",
    "sqeuclidean",
    "yule",
]
P_VALUES = [1, 2, 5, 10]
COLALIGN_VALUES = ["intersect", "force-align", "none"]


# kulsinski distance is no longer present after scipy 1.11
# kulczynski1 and sokalmichener were removed in scipy 1.17
# (sokalmichener is identical to rogerstanimoto, which stays in METRIC_VALUES)
if _check_soft_dependencies("scipy<1.11.0", severity="none"):
    METRIC_VALUES.append("kulsinski")
elif _check_soft_dependencies("scipy<1.17.0", severity="none"):
    METRIC_VALUES.append("kulczynski1")
if _check_soft_dependencies("scipy<1.17.0", severity="none"):
    METRIC_VALUES.append("sokalmichener")


@pytest.mark.skipif(
    not run_test_for_class(ScipyDist),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_scipydist(X1, X2, X1_df, X2_df):
    """Test runner for numpy and dataframe tests."""
    # test numpy
    _run_scipy_dist_test(X1, X2)

    # test dataframe
    _run_scipy_dist_test(X1_df, X2_df)


def _run_scipy_dist_test(x, y):
    # default parameters
    default_params = ScipyDist()
    default_params_transformation = np.around(
        (default_params.transform(x, y)), decimals=3
    )
    assert np.array_equal(
        np.array(
            [
                [2.318, 1.657, 1.582, 1.502, 1.461],
                [1.79, 1.249, 1.715, 1.656, 1.449],
                [2.424, 2.083, 2.28, 1.735, 1.73],
                [1.602, 1.012, 1.658, 1.167, 0.901],
                [2.219, 1.643, 1.373, 1.005, 1.216],
            ]
        ),
        default_params_transformation,
    ), "Error occurred testing on default parameters, result is not correct"

    for metric in METRIC_VALUES:
        for p in P_VALUES:
            for colalign in COLALIGN_VALUES:
                metric_params = ScipyDist(metric=metric, p=p, colalign=colalign)
                metric_params_transformation = metric_params.transform(x, y)
                assert isinstance(metric_params_transformation, np.ndarray), (
                    f"Error occurred testing on following parameters"
                    f"metric={metric}, p={p}, colalign={colalign}"
                )


@pytest.mark.skipif(
    not run_test_for_class(ScipyDist),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_scipy_dist_var_weights(X1, X2, X1_df, X2_df):
    """Test that var_weights scales columns, for array and frame input."""
    for x, y in [(X1, X2), (X1_df, X2_df)]:
        x_arr = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)
        y_arr = y.to_numpy() if hasattr(y, "to_numpy") else np.asarray(y)
        n_features = x_arr.shape[1]
        var_weights = np.arange(1, n_features + 1, dtype="float")

        # weighted transform should equal unweighted transform of scaled arrays
        result = ScipyDist(var_weights=var_weights).transform(x, y)
        expected = ScipyDist().transform(x_arr * var_weights, y_arr * var_weights)
        assert np.allclose(result, expected)

        # self-transform should give a symmetric matrix with zero diagonal
        result_self = ScipyDist(var_weights=var_weights).transform(x)
        assert np.allclose(result_self, result_self.T)
        assert np.allclose(np.diag(result_self), 0)

        # mismatched weight length should raise
        with pytest.raises(ValueError, match="weights vector length"):
            ScipyDist(var_weights=np.ones(n_features + 1)).transform(x, y)
