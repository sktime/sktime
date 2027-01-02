"""Test suite for numba distances."""

__author__ = ["chrisholder"]

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_almost_equal
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.dists_kernels._numba_distances._distance import (
    _METRIC_INFOS,
    distance,
    distance_factory,
)
from sktime.dists_kernels._numba_distances.base import MetricInfo, NumbaDistance
from sktime.dists_kernels._numba_distances.tests._expected_results import (
    _expected_distance_results,
)
from sktime.dists_kernels._numba_distances.tests._shared_tests import (
    _test_incorrect_parameters,
    _test_metric_parameters,
)
from sktime.dists_kernels._numba_distances.tests._utils import (
    create_test_distance_numpy,
)
from sktime.tests.test_switch import run_test_for_class, run_test_module_changed

_ran_once = False


def _validate_distance_result(
    x: np.ndarray,
    y: np.ndarray,
    metric_str: str,
    distance_factory: Callable,
    distance_function: Callable,
    distance_numba_class: NumbaDistance,
    kwargs_dict: dict = None,
    expected_result: float = None,
):
    """Validate the distance gives desired result.

    Parameters
    ----------
    x: np.ndarray
        First time series.
    y: np.ndarray
        Second timeseries.
    metric_str: str
        Metric string name.
    distance_factory: Callable
        Distance factory callable
    distance_function: Callable
        Distance function callable
    distance_numba_class: Callable
        NumbaDistance class
    kwargs_dict: dict
        Extra kwargs
    expected_result:
        float that is the expected result of tests.
    """
    if expected_result is None:
        return
    if kwargs_dict is None:
        kwargs_dict = {}
    metric_str_result = distance(x, y, metric=metric_str, **kwargs_dict)

    assert isinstance(metric_str_result, float), (
        f"The result for a distance using the string: {metric_str} as the "
        f'"metric" parameter should return a float. The return type provided is of '
        f"type {type(metric_str_result)}"
    )
    global _ran_once
    _ran_once = False

    if _ran_once is False:
        _ran_once = True
        metric_factory_result = distance(x, y, metric=distance_factory, **kwargs_dict)
        metric_numba_class_result = distance(
            x, y, metric=distance_numba_class, **kwargs_dict
        )
        metric_dist_func_result = distance(
            x, y, metric=distance_function, **kwargs_dict
        )

        distance_func_result = distance_function(x, y, **kwargs_dict)

        assert isinstance(metric_factory_result, float), (
            f"The result for a distance using the distance factory: "
            f'{distance_factory} as the "metric" parameter should return a float. '
            f"The return type provided is of type {type(metric_factory_result)}"
        )

        assert isinstance(metric_numba_class_result, float), (
            f"The result for a distance using the NumbaDistance class: "
            f'{distance_numba_class} as the "metric" parameter should return a float. '
            f"The return type provided is of type {type(metric_numba_class_result)}."
        )

        assert isinstance(distance_func_result, float), (
            f"The result for a distance using the NumbaDistance class: "
            f'{distance_numba_class} as the "metric" parameter should return a float. '
            f"The return type provided is of type {type(distance_func_result)}."
        )

        assert metric_str_result == metric_factory_result, (
            f'The result of using the string: {metric_str} as the "metric" parameter'
            f"result does not equal the result of using the distance factory: "
            f'{distance_factory} as the "metric" parameter. These results should be '
            f"equal. The result of the distance calculation where metric={metric_str} "
            f"is {metric_str_result}. The result of the distance calculation where "
            f"metric={distance_factory} is {metric_factory_result}."
        )

        assert metric_str_result == metric_numba_class_result, (
            f'The result of using the string: {metric_str} as the "metric" parameter'
            f"result does not equal the result of using a NumbaDistance class: "
            f'{distance_numba_class} as the "metric" parameter. These results should '
            f"be equal. "
            f"The result of the distance calculation where metric={metric_str} is "
            f"{metric_str_result}. The result of the distance calculation where "
            f"metric={distance_numba_class} is {metric_numba_class_result}."
        )

        assert metric_str_result == metric_dist_func_result, (
            f'The result of using the string: {metric_str} as the "metric" parameter'
            f"result does not equal the result of using a NumbaDistance class: "
            f'{distance_function} as the "metric" parameter. These results should be '
            f"equal."
            f"The result of the distance calculation where metric={metric_str} is "
            f"{metric_str_result}. The result of the distance calculation where "
            f"metric={distance_function} is {metric_dist_func_result}."
        )

        assert metric_str_result == distance_func_result, (
            f'The result of using the string: {metric_str} as the "metric" parameter'
            f"result does not equal the result of using a distance function: "
            f"{distance_function}. These results should be equal. "
            f"The result of the distance calculation where metric={metric_str} is "
            f"{metric_str_result}. Then result of the distance function "
            f"{distance_function} is {distance_func_result}."
        )

    metric_str_result_to_self = distance(x, x, metric=metric_str, **kwargs_dict)

    if metric_str != "twe":
        assert metric_str_result_to_self == 0, (
            f"The distance when given two of the same time series e.g."
            f"distance(x, x, ...), result should equal 0. This criteria is not met for "
            f"the metric {metric_str}. The result was {metric_str_result_to_self}"
        )

    if expected_result is not None:
        assert_almost_equal(metric_str_result, expected_result, 5)


@pytest.mark.skipif(
    not _check_soft_dependencies("numba", severity="none")
    or not run_test_module_changed("sktime.dists_kernels._numba_distances"),  # noqa: E501
    reason="skip test if required soft dependency not available",
)
@pytest.mark.parametrize("dist", _METRIC_INFOS)
def test_distance(dist: MetricInfo) -> None:
    """Test distance.

    Parameters
    ----------
    dist: MetricInfo
        MetricInfo NamedTuple containing data for distance metric.
    """
    name = dist.canonical_name
    distance_numba_class = dist.dist_instance
    distance_function = dist.dist_func
    distance_factory = distance_numba_class.distance_factory

    if not run_test_for_class(distance_function):
        return None

    _validate_distance_result(
        x=np.array([10.0]),
        y=np.array([15.0]),
        metric_str=name,
        distance_factory=distance_factory,
        distance_function=distance_function,
        distance_numba_class=distance_numba_class,
        expected_result=_expected_distance_results[name][0],
    )

    _validate_distance_result(
        x=create_test_distance_numpy(10),
        y=create_test_distance_numpy(10, random_state=2),
        metric_str=name,
        distance_factory=distance_factory,
        distance_function=distance_function,
        distance_numba_class=distance_numba_class,
        expected_result=_expected_distance_results[name][1],
    )

    _validate_distance_result(
        x=create_test_distance_numpy(10, 10),
        y=create_test_distance_numpy(10, 10, random_state=2),
        metric_str=name,
        distance_factory=distance_factory,
        distance_function=distance_function,
        distance_numba_class=distance_numba_class,
        expected_result=_expected_distance_results[name][2],
    )


@pytest.mark.skipif(
    not _check_soft_dependencies("numba", severity="none")
    or not run_test_module_changed("sktime.dists_kernels._numba_distances"),  # noqa: E501
    reason="skip test if required soft dependency not available",
)
def test_metric_parameters():
    """Ensure different parameters can be passed to distance."""
    _test_metric_parameters(distance)


@pytest.mark.skipif(
    not _check_soft_dependencies("numba", severity="none")
    or not run_test_module_changed("sktime.dists_kernels._numba_distances"),  # noqa: E501
    reason="skip test if required soft dependency not available",
)
def test_incorrect_parameters():
    """Ensure incorrect parameters raise errors."""
    _test_incorrect_parameters(distance)


@pytest.mark.skipif(
    not _check_soft_dependencies("numba", severity="none")
    or not run_test_module_changed("sktime.dists_kernels._numba_distances"),  # noqa: E501
    reason="skip test if required soft dependency not available",
)
def test_distance_factory_1d():
    """Test distance factory works with 1d and 2d."""
    x = create_test_distance_numpy(100)
    y = create_test_distance_numpy(100, random_state=2)
    callable = distance_factory(x, y, metric="dtw")

    first = callable(x, y)

    x = create_test_distance_numpy(10, 100)
    y = create_test_distance_numpy(10, 100, random_state=2)

    second = callable(x, y)

    np.testing.assert_almost_equal(first, 14.906015491572047, decimal=5)
    np.testing.assert_almost_equal(second, 422.81946268212846, decimal=5)


@pytest.mark.skipif(
    not _check_soft_dependencies("numba", severity="none")
    or not run_test_module_changed("sktime.dists_kernels._numba_distances"),  # noqa: E501
    reason="skip test if required soft dependency not available",
)
def test_rolling_dp_matches_cost_matrix_with_holes_and_bounds():
    """Verify 1-row DP and parallel pairwise kernels match 2D cost matrices.

    Tests unbounded, Sakoe-Chiba, Itakura, and custom bounding matrices with
    interior non-finite holes across univariate and multivariate series.
    """
    from sktime.dists_kernels._numba_distances import pairwise_distance
    from sktime.dists_kernels._numba_distances._dtw_numba import _cost_matrix as dtw_cm
    from sktime.dists_kernels._numba_distances._edr_numba import _edr_cost_matrix
    from sktime.dists_kernels._numba_distances._erp_numba import _erp_cost_matrix
    from sktime.dists_kernels._numba_distances._lcss_numba import _sequence_cost_matrix
    from sktime.dists_kernels._numba_distances._msm_numba import (
        _cost_matrix as msm_cm,
    )
    from sktime.dists_kernels._numba_distances._twe_numba import _twe_cost_matrix
    from sktime.dists_kernels._numba_distances._wdtw_numba import _weighted_cost_matrix

    rng = np.random.default_rng(123)
    x_u = rng.standard_normal((1, 25))
    y_u = rng.standard_normal((1, 25))
    x_m = rng.standard_normal((4, 20))
    y_m = rng.standard_normal((4, 20))

    # Custom bounding matrix with interior holes
    bm_u = np.full((25, 25), np.inf)
    for i in range(25):
        bm_u[i, max(0, i - 4) : min(25, i + 5)] = 0.0
    bm_u[10, 10:15] = np.inf
    bm_u[18, 16:20] = np.inf

    bm_m = np.zeros((20, 20))
    bm_m[5, 3:8] = np.inf
    bm_m[12, 10:15] = np.inf

    bm_m_twe = np.zeros((21, 21))
    bm_m_twe[5, 3:8] = np.inf
    bm_m_twe[12, 10:15] = np.inf

    np.testing.assert_allclose(
        distance(x_u, y_u, metric="dtw", bounding_matrix=bm_u),
        dtw_cm(x_u, y_u, bm_u)[-1, -1],
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        distance(x_m, y_m, metric="dtw", bounding_matrix=bm_m),
        dtw_cm(x_m, y_m, bm_m)[-1, -1],
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        distance(x_u, y_u, metric="wdtw", g=0.05, bounding_matrix=bm_u),
        _weighted_cost_matrix(x_u, y_u, bm_u, 0.05)[-1, -1],
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        distance(x_u, y_u, metric="msm", c=0.5, bounding_matrix=bm_u),
        msm_cm(x_u, y_u, bm_u, 0.5)[-1, -1],
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        distance(x_u, y_u, metric="edr", epsilon=0.5, bounding_matrix=bm_u),
        _edr_cost_matrix(x_u, y_u, bm_u, 0.5)[-1, -1] / 25.0,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        distance(x_u, y_u, metric="lcss", epsilon=0.5, bounding_matrix=bm_u),
        1.0 - _sequence_cost_matrix(x_u, y_u, bm_u, 0.5)[-1, -1] / 25.0,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        distance(x_u, y_u, metric="erp", g=0.0, bounding_matrix=bm_u),
        _erp_cost_matrix(x_u, y_u, bm_u, 0.0)[-1, -1],
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        distance(x_m, y_m, metric="twe", bounding_matrix=bm_m_twe),
        _twe_cost_matrix(x_m, y_m, bm_m_twe, 1.0, 0.001, 2)[-1, -1],
        rtol=1e-13,
    )

    # Pairwise consistency across bounding modes
    X_batch = rng.standard_normal((8, 3, 20))
    for metric in ["dtw", "ddtw", "wdtw", "wddtw", "edr", "lcss", "erp", "twe"]:
        for kw in [{}, {"window": 0.2}, {"itakura_max_slope": 0.5}]:
            pw_sym = pairwise_distance(X_batch, metric=metric, **kw)
            for i in range(8):
                for j in range(i + 1, 8):
                    d_ij = distance(X_batch[i], X_batch[j], metric=metric, **kw)
                    np.testing.assert_allclose(pw_sym[i, j], d_ij, rtol=1e-13)
                    np.testing.assert_allclose(pw_sym[j, i], d_ij, rtol=1e-13)


@pytest.mark.skipif(
    not _check_soft_dependencies("numba", severity="none")
    or not run_test_module_changed("sktime.dists_kernels._numba_distances"),  # noqa: E501
    reason="skip test if required soft dependency not available",
)
def test_numba_elastic_distances_edge_cases_and_bounds():
    """Cover hole clearing, LCSS <= epsilon, Sakoe-Chiba orientation, MSM, TWE, DDTW."""
    from numba import njit

    from sktime.dists_kernels._numba_distances import (
        distance_alignment_path,
        pairwise_distance,
    )
    from sktime.dists_kernels._numba_distances._dtw_numba import _cost_matrix as dtw_cm
    from sktime.dists_kernels._numba_distances._edr_numba import _edr_cost_matrix
    from sktime.dists_kernels._numba_distances._lcss_numba import _sequence_cost_matrix
    from sktime.dists_kernels._numba_distances._msm_numba import (
        _cost_matrix as msm_cm,
    )
    from sktime.dists_kernels._numba_distances._twe_numba import _twe_cost_matrix
    from sktime.dists_kernels._numba_distances._wdtw_numba import _weighted_cost_matrix
    from sktime.dists_kernels._numba_distances.base import DistanceCallable

    # 1. Custom distance factory invoked exactly once in scalar & pairwise calls
    calls = {"n": 0}

    def counting_factory(x, y) -> DistanceCallable:
        calls["n"] += 1
        n_calls = float(calls["n"])

        @njit
        def _dist(a, b):
            return n_calls

        return _dist

    x_s = np.array([[1.0, 2.0]])
    y_s = np.array([[3.0, 4.0]])
    assert distance(x_s, y_s, metric=counting_factory) == 1.0
    calls["n"] = 0
    pw_cnt = pairwise_distance(x_s[None], y_s[None], metric=counting_factory)
    assert pw_cnt[0, 0] == 1.0

    # 2. Hole-aware DTW & WDTW clear excluded cells (1D and multivariate)
    bm_hole = np.zeros((3, 3))
    bm_hole[2, 1] = np.inf
    bm_hole[2, 2] = np.inf
    for x_h, y_h in [
        (np.array([[0.0, 1.0, 2.0]]), np.array([[3.0, 4.0, 5.0]])),
        (
            np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0]]),
            np.array([[3.0, 4.0, 5.0], [2.0, 1.0, 0.0]]),
        ),
    ]:
        assert np.isinf(distance(x_h, y_h, metric="dtw", bounding_matrix=bm_hole))
        assert np.isinf(
            distance(x_h, y_h, metric="wdtw", g=0.0, bounding_matrix=bm_hole)
        )
    bm_dtw = np.zeros((3, 3))
    bm_dtw[0, 1] = np.inf
    bm_dtw[2, 1] = np.inf
    bm_dtw[2, 2] = np.inf
    x1 = np.array([[0.0, 1.0, 2.0]])
    y1 = np.array([[3.0, 4.0, 5.0]])
    assert np.isinf(distance(x1, y1, metric="dtw", bounding_matrix=bm_dtw))
    assert np.isinf(distance(x1, y1, metric="wdtw", g=0.0, bounding_matrix=bm_dtw))
    assert np.isinf(dtw_cm(x1, y1, bm_dtw)[-1, -1])
    assert np.isinf(_weighted_cost_matrix(x1, y1, bm_dtw, 0.0)[-1, -1])

    # 3. Hole-free bounded EDR & LCSS clear excluded cells (1D and multivariate)
    bm_empty_row = np.zeros((3, 3))
    bm_empty_row[2, :] = np.inf
    x2 = np.array([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]])
    y2 = np.array([[0.0, 1.0, 3.0], [2.0, 1.0, 1.0]])
    for x_e, y_e in [(x1, y1), (x2, y2)]:
        np.testing.assert_allclose(
            distance(x_e, y_e, metric="edr", epsilon=0.5, bounding_matrix=bm_empty_row),
            _edr_cost_matrix(x_e, y_e, bm_empty_row, 0.5)[-1, -1] / 3.0,
            rtol=1e-13,
        )
        np.testing.assert_allclose(
            distance(
                x_e, y_e, metric="lcss", epsilon=0.5, bounding_matrix=bm_empty_row
            ),
            1.0 - _sequence_cost_matrix(x_e, y_e, bm_empty_row, 0.5)[-1, -1] / 3.0,
            rtol=1e-13,
        )

    # 4. EDR validates bounding parameters even when x == y
    x_eq = np.array([[0.0, 1.0, 2.0]])
    with pytest.raises(ValueError):
        distance(x_eq, x_eq, metric="edr", window=1)
    with pytest.raises(ValueError):
        distance(x_eq, x_eq, metric="edr", window=0.2, itakura_max_slope=0.5)

    # 5. LCSS inclusive match (sqrt(dsq) <= epsilon)
    assert (
        distance(np.array([[0.0]]), np.array([[1.0]]), metric="lcss", epsilon=1.0)
        == 0.0
    )
    bm_1x1 = np.zeros((1, 1))
    assert (
        distance(
            np.array([[0.0]]),
            np.array([[1.0]]),
            metric="lcss",
            epsilon=1.0,
            bounding_matrix=bm_1x1,
        )
        == 0.0
    )

    # 6. Sakoe-Chiba orientation consistent across resolve_bounding_matrix,
    # distance, pairwise_distance, and distance_alignment_path
    from sktime.dists_kernels._numba_distances._lower_bounding_numba import (
        _sakoe_chiba_bounds,
    )
    from sktime.dists_kernels._numba_distances.lower_bounding import (
        resolve_bounding_matrix,
    )

    for lx, ly in [(3, 5), (5, 3)]:
        xa = np.zeros((1, lx))
        ya = np.zeros((1, ly))
        bm = resolve_bounding_matrix(xa, ya, window=0.5)
        rs, re = _sakoe_chiba_bounds(lx, ly, 0.5)
        expected_finite = np.full((lx, ly), np.inf)
        for r in range(lx):
            expected_finite[r, rs[r] : re[r]] = 0.0
        np.testing.assert_array_equal(bm, expected_finite)
        d_sc = distance(xa, ya, metric="dtw", bounding_matrix=bm)
        pw_sc = pairwise_distance(xa[None], ya[None], metric="dtw", window=0.5)
        assert (np.isinf(d_sc) and np.isinf(pw_sc[0, 0])) or np.isclose(
            d_sc, pw_sc[0, 0]
        )
    xa35 = np.zeros((1, 3))
    ya35 = np.zeros((1, 5))
    _, d_ap, bm_ap = distance_alignment_path(
        xa35, ya35, metric="dtw", window=0.5, return_cost_matrix=True
    )
    np.testing.assert_allclose(d_ap, distance(xa35, ya35, metric="dtw", window=0.5))
    assert bm_ap.shape == (3, 5)

    # 7. MSM synchronizes row[0] with col0 and clears first bounded row prefix
    bm_all = np.zeros((3, 3))
    assert np.isclose(
        distance(np.array([[0.0, 4.0]]), np.array([[0.0]]), metric="msm", c=1.0),
        msm_cm(np.array([[0.0, 4.0]]), np.array([[0.0]]), bm_all, 1.0)[-1, -1],
    )
    assert np.isclose(
        distance(
            np.array([[0.0, 4.0, 8.0]]),
            np.array([[0.0, 0.0, 0.0]]),
            metric="msm",
            c=1.0,
            bounding_matrix=bm_all,
        ),
        msm_cm(np.array([[0.0, 4.0, 8.0]]), np.array([[0.0, 0.0, 0.0]]), bm_all, 1.0)[
            -1, -1
        ],
    )
    bm_msm = np.zeros((3, 3))
    bm_msm[1, :2] = np.inf
    np.testing.assert_allclose(
        distance(
            np.array([[1.0, 3.0, 4.0]]),
            np.array([[3.0, 5.0, 2.0]]),
            metric="msm",
            c=1.0,
            bounding_matrix=bm_msm,
        ),
        msm_cm(np.array([[1.0, 3.0, 4.0]]), np.array([[3.0, 5.0, 2.0]]), bm_msm, 1.0)[
            -1, -1
        ],
        rtol=1e-13,
    )

    # 8. Bounded symmetric pairwise computes diagonal self-distances
    bm_diag = np.zeros((4, 4))
    bm_diag[0, 0] = np.inf
    X_1 = np.arange(4.0).reshape(1, 1, 4)
    for m_name in ["dtw", "ddtw", "wdtw", "wddtw"]:
        pw_diag = pairwise_distance(X_1, metric=m_name, bounding_matrix=bm_diag)
        assert np.isinf(pw_diag[0, 0])

    # 9. Custom derivative with varying output lengths in DDTW & WDDTW
    @njit
    def _var_len_deriv(q):
        if q[0, 0] < 2.0:
            return q[:, :1]
        return q

    X_var = np.array([[[2.0, 3.0, 4.0]], [[0.0, 7.0, 8.0]], [[1.0, 7.0, 8.0]]])
    for m_name in ["ddtw", "wddtw"]:
        pw_var = pairwise_distance(
            X_var, metric=m_name, compute_derivative=_var_len_deriv
        )
        for i in range(3):
            for j in range(3):
                d_sc = distance(
                    X_var[i], X_var[j], metric=m_name, compute_derivative=_var_len_deriv
                )
                np.testing.assert_allclose(pw_var[i, j], d_sc, rtol=1e-13)

    # 10. TWE first-row infinite boundary & skipped interior cell zero cost
    bm_twe1 = np.zeros((3, 3))
    bm_twe1[1, :2] = np.inf
    np.testing.assert_allclose(
        distance(
            np.array([[10.0, 10.0]]),
            np.array([[0.0, 10.0]]),
            metric="twe",
            bounding_matrix=bm_twe1,
        ),
        _twe_cost_matrix(
            np.array([[10.0, 10.0]]), np.array([[0.0, 10.0]]), bm_twe1, 1.0, 0.001, 2
        )[-1, -1],
        rtol=1e-13,
    )
    bm_twe2 = np.zeros((3, 3))
    bm_twe2[2, 1] = np.inf
    np.testing.assert_allclose(
        distance(
            np.array([[0.0, 0.0]]),
            np.array([[10.0, 10.0]]),
            metric="twe",
            bounding_matrix=bm_twe2,
        ),
        _twe_cost_matrix(
            np.array([[0.0, 0.0]]), np.array([[10.0, 10.0]]), bm_twe2, 1.0, 0.001, 2
        )[-1, -1],
        rtol=1e-13,
    )
    x_twe_nd = np.array([[10.0, 10.0], [1.0, 2.0]])
    y_twe_nd = np.array([[0.0, 10.0], [3.0, 4.0]])
    np.testing.assert_allclose(
        distance(x_twe_nd, y_twe_nd, metric="twe", bounding_matrix=bm_twe1),
        _twe_cost_matrix(x_twe_nd, y_twe_nd, bm_twe1, 1.0, 0.001, 2)[-1, -1],
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        distance(x_twe_nd, y_twe_nd, metric="twe", bounding_matrix=bm_twe2),
        _twe_cost_matrix(x_twe_nd, y_twe_nd, bm_twe2, 1.0, 0.001, 2)[-1, -1],
        rtol=1e-13,
    )
