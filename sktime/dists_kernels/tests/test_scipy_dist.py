"""Tests for scipy interface."""

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.dists_kernels.compose_tab_to_panel import AggrDist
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


if _check_soft_dependencies("scipy<1.11.0", severity="none"):
    METRIC_VALUES.append("kulsinski")
elif _check_soft_dependencies("scipy<1.17.0", severity="none"):
    METRIC_VALUES.append("kulczynski1")
# kulsinski distance is no longer present after scipy 1.17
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
class TestScipyDistColalign:
    """Tests that columns of data frames are aligned as described for colalign."""

    X = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [10.0, 30.0, 20.0]})
    # same rows as X, with the columns in another order
    X2 = X[["b", "a"]]

    @pytest.mark.parametrize("colalign", ["intersect", "force-align"])
    def test_permuted_columns(self, colalign):
        """Columns are matched by name."""
        dist = ScipyDist(colalign=colalign)
        np.testing.assert_allclose(dist(self.X, self.X2), dist(self.X))

    def test_none_uses_position(self):
        """Columns are matched by position."""
        dist = ScipyDist(colalign="none")
        expected = dist(self.X.to_numpy(), self.X2.to_numpy())
        np.testing.assert_allclose(dist(self.X, self.X2), expected)

    def test_intersect_discards_other_columns(self):
        """Only the common columns are used."""
        X = self.X.assign(only_X=5.0)
        X2 = self.X2.assign(only_X2=7.0)
        np.testing.assert_allclose(ScipyDist()(X, X2), ScipyDist()(self.X))

    def test_intersect_without_common_columns(self):
        """Without common columns, columns are matched by position."""
        X2 = self.X.add_prefix("other_")
        np.testing.assert_allclose(ScipyDist()(self.X, X2), ScipyDist()(self.X))

    def test_force_align_different_columns(self):
        """Different sets of columns are an error."""
        with pytest.raises(ValueError, match="different columns"):
            ScipyDist(colalign="force-align")(self.X, self.X.add_prefix("other_"))

    @pytest.mark.parametrize("colalign", ["intersect", "force-align", "none"])
    def test_duplicate_column_names(self, colalign):
        """Equal columns need no alignment, also if names are not unique."""
        X = self.X.set_axis(["a", "a"], axis=1)
        dist = ScipyDist(colalign=colalign)
        np.testing.assert_allclose(dist(X, X.copy()), dist(X.to_numpy()))

    @pytest.mark.parametrize("dtype", ["category", "bool"])
    def test_columns_of_other_dtypes(self, dtype):
        """Columns with numeric values of other dtypes are not dropped."""
        X = self.X.astype(dtype)
        np.testing.assert_allclose(ScipyDist()(X, X[["b", "a"]]), ScipyDist()(X))
        assert ScipyDist()(X).max() > 0

    @pytest.mark.parametrize("colalign", ["intersect", "force-align"])
    def test_nan_column_name(self, colalign):
        """A missing column name is equal to itself."""
        X = self.X.set_axis([np.nan, 1.0], axis=1)
        dist = ScipyDist(colalign=colalign)
        np.testing.assert_allclose(dist(X, X.iloc[:, ::-1]), dist(X))

    @pytest.mark.parametrize("colalign", ["intersect", "force-align"])
    def test_duplicate_names_cannot_be_aligned(self, colalign):
        """Columns to be reordered must have unique names."""
        X = self.X.assign(c=1.0).set_axis(["a", "a", "b"], axis=1)
        with pytest.raises(ValueError, match="unique"):
            ScipyDist(colalign=colalign)(X, X.iloc[:, ::-1])

    def test_metric_weights_follow_columns(self):
        """Metric weights are selected together with the columns of X."""
        kwargs = {"w": [1.0, 2.0]}
        X2 = self.X[["b"]].assign(c=7.0)
        res = ScipyDist(metric_kwargs=kwargs)(self.X, X2)
        expected = ScipyDist(metric_kwargs={"w": [2.0]})(self.X[["b"]])
        np.testing.assert_allclose(res, expected)
        assert kwargs == {"w": [1.0, 2.0]}

    @pytest.mark.parametrize("as_numpy", [True, False])
    def test_var_weights(self, as_numpy):
        """Columns are multiplied by var_weights."""
        X = self.X.to_numpy() if as_numpy else self.X
        res = ScipyDist(var_weights=[1.0, 2.0])(X)
        np.testing.assert_allclose(res, ScipyDist()(self.X * [1.0, 2.0]))

    def test_var_weights_follow_columns(self):
        """var_weights are selected together with the columns of X."""
        X2 = self.X[["b"]].assign(c=7.0)
        res = ScipyDist(var_weights=[1.0, 2.0])(self.X, X2)
        np.testing.assert_allclose(res, ScipyDist()(self.X[["b"]] * 2.0))

    @pytest.mark.parametrize("colalign", ["intersect", "none"])
    def test_multiindex_and_flat_columns(self, colalign):
        """Names with different numbers of levels are matched by position."""
        X2 = self.X.set_axis(pd.MultiIndex.from_product([["m"], ["a", "b"]]), axis=1)
        dist = ScipyDist(colalign=colalign)
        np.testing.assert_allclose(dist(self.X, X2), ScipyDist()(self.X))
        np.testing.assert_allclose(dist(X2, self.X), ScipyDist()(self.X))

    def test_timestamp_and_string_names(self):
        """A string is not the same name as a timestamp."""
        names = pd.Index(["2020-01-01", "2020-01-02"])
        X = self.X.set_axis(pd.to_datetime(names), axis=1)
        X2 = self.X.set_axis(names, axis=1)
        np.testing.assert_allclose(ScipyDist()(X, X2), ScipyDist()(self.X))

    def test_mahalanobis_matrix_of_dropped_columns(self):
        """A matrix for all columns of X does not fit a selection of them."""
        dist = ScipyDist("mahalanobis", metric_kwargs={"VI": np.eye(2)})
        assert dist(self.X, self.X[["b", "a"]]).shape == (len(self.X), len(self.X))
        with pytest.raises(ValueError, match="VI must have"):
            dist(self.X, self.X[["b"]])

    @pytest.mark.parametrize("metric", ["seuclidean", "se"])
    def test_variances_follow_columns(self, metric):
        """V of seuclidean is selected together with the columns of X."""
        kwargs = {"V": [1.0, 4.0]}
        res = ScipyDist(metric, metric_kwargs=kwargs)(self.X, self.X[["b"]])
        np.testing.assert_allclose(res, ScipyDist()(self.X[["b"]] / 2.0))
        assert kwargs == {"V": [1.0, 4.0]}

    def test_callable_metric_with_own_arguments(self):
        """Arguments V and VI of a callable metric are passed on unchanged."""
        kwargs = {"V": [1.0, 4.0], "VI": [[1.0], [1.0, 2.0]]}

        def metric(u, v, V, VI):
            return float(V is kwargs["V"] and VI is kwargs["VI"])

        res = ScipyDist(metric, metric_kwargs=kwargs)(self.X, self.X[["b"]])
        np.testing.assert_array_equal(res, 1.0)

    @pytest.mark.parametrize(
        "params", [{"var_weights": [1, 4]}, {"metric_kwargs": {"w": [1, 4]}}]
    )
    def test_weights_are_not_symmetric(self, params):
        """Weights follow the columns of X, so AggrDist must compute both directions."""
        X = pd.DataFrame({"a": [0.0], "b": [0.0]})
        X2 = pd.DataFrame({"b": [1.0], "a": [0.0]})
        dist = ScipyDist("cityblock", **params)
        res = AggrDist(dist)([X, X2])
        np.testing.assert_allclose(res, [[0.0, 4.0], [1.0, 0.0]])

    def test_var_weights_series(self):
        """var_weights can be a pandas Series."""
        res = ScipyDist(var_weights=pd.Series([1.0, 2.0]))(self.X)
        np.testing.assert_allclose(res, ScipyDist(var_weights=[1.0, 2.0])(self.X))
