"""Tests for BoxCoxTransformer."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["mloning"]
__all__ = []

from fractions import Fraction

import numpy as np
import pytest

from sktime.datasets import load_airline
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.boxcox import BoxCoxTransformer, LogTransformer


@pytest.mark.skipif(
    not run_test_for_class(BoxCoxTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_boxcox_against_scipy():
    """Test boxcox transformer vs the scipy boxvox function."""
    from scipy.stats import boxcox

    y = load_airline()

    t = BoxCoxTransformer()
    actual = t.fit_transform(y)

    excepted, expected_lambda = boxcox(y.values)

    np.testing.assert_array_equal(actual, excepted)
    assert t.lambda_ == expected_lambda


@pytest.mark.skipif(
    not run_test_for_class(BoxCoxTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("bounds", [(0, 1), (-1, 0), (-1, 2)])
@pytest.mark.parametrize(
    "method, sp", [("mle", None), ("pearsonr", None), ("guerrero", 5)]
)
def test_lambda_bounds(bounds, method, sp):
    y = load_airline()
    t = BoxCoxTransformer(bounds=bounds, method=method, sp=sp)
    t.fit(y)
    assert bounds[0] < t.lambda_ < bounds[1]


@pytest.mark.skipif(
    not run_test_for_class(BoxCoxTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "bounds, r_lambda",
    [
        ((0, 1), 6.61069613518961e-05),
        ((-1, 0), -0.156975034727656),
        ((-1, 2), -0.156981228426408),
    ],
)
def test_guerrero_against_r_implementation(bounds, r_lambda):
    """Test BoxCoxTransformer against forecast guerrero method.

    Testing lambda values estimated by the R implementation of the Guerrero method
    https://github.com/robjhyndman/forecast/blob/master/R/guerrero.R
    against the guerrero method in BoxCoxTransformer.
    R code to generate the hardcoded value for bounds=(-1, 2) used in the test
    ('Airline.csv' contains the data from 'load_airline()'):
        airline_file <- read.csv(file = 'Airline.csv')[,c('Passengers')]
        airline.ts <- ts(airline_file)
        guerrero(airline.ts, lower=-1, upper=2, nonseasonal.length = 20)
    Output:
        -0.156981228426408
    """
    y = load_airline()
    t = BoxCoxTransformer(bounds=bounds, method="guerrero", sp=20)
    t.fit(y)
    np.testing.assert_almost_equal(t.lambda_, r_lambda, decimal=4)


@pytest.mark.skipif(
    not run_test_for_class(LogTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_log_transformer_roundtrip():
    """Test LogTransformer forward and inverse transforms match np.log and np.exp."""
    y = load_airline()
    t = LogTransformer(offset=2.0, scale=0.5)
    transformed = t.fit_transform(y)
    np.testing.assert_allclose(
        transformed.to_numpy(), np.log(0.5 * (y.to_numpy() + 2.0))
    )
    restored = t.inverse_transform(transformed)
    np.testing.assert_allclose(restored.to_numpy(), y.to_numpy())


@pytest.mark.skipif(
    not run_test_for_class(LogTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"scale": 10**20},
        {"offset": Fraction(1, 2), "scale": Fraction(1, 2)},
    ],
)
def test_log_transformer_rational_params(kwargs):
    """Test LogTransformer handles large int and Fraction parameters."""
    X = np.array([[1.0], [2.0], [3.0]])
    t = LogTransformer(**kwargs)
    transformed = t.fit_transform(X)
    restored = t.inverse_transform(transformed)
    np.testing.assert_allclose(restored, X)


@pytest.mark.skipif(
    not run_test_for_class(LogTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_log_transformer_exact_int64_offset():
    """Test LogTransformer preserves exact integer addition before log."""
    X = np.array([[-(2**53)], [-(2**53) + 1]], dtype=np.int64)
    t = LogTransformer(offset=2**53 + 1)
    transformed = t.fit_transform(X)
    np.testing.assert_allclose(transformed, np.array([[0.0], [np.log(2.0)]]))


@pytest.mark.skipif(
    not run_test_for_class(LogTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_log_transformer_float32_rational_promotion():
    """Test LogTransformer promotes float32 when rationals exceed float32 range."""
    X_inv = np.array([[0.0], [1.0]], dtype=np.float32)
    restored = (
        LogTransformer(scale=Fraction(10**40)).fit(X_inv).inverse_transform(X_inv)
    )
    np.testing.assert_allclose(restored, np.exp(X_inv.astype(np.float64)) / 1e40)

    X_fwd = np.array([[1.0], [2.0]], dtype=np.float32)
    transformed = LogTransformer(scale=Fraction(1, 10**50)).fit_transform(X_fwd)
    np.testing.assert_allclose(transformed, np.log(X_fwd.astype(np.float64) * 1e-50))


@pytest.mark.skipif(
    not run_test_for_class(LogTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_log_transformer_unrepresentable_rational_raises():
    """Test LogTransformer rejects rational parameters outside floating range."""
    X = np.array([[1.0], [2.0], [3.0]])
    with pytest.raises(ValueError, match="non-zero"):
        LogTransformer(scale=Fraction(1, 10**5000))

    t = LogTransformer(scale=10**5000)
    with pytest.raises(ValueError, match="cannot be represented"):
        t._transform(X)
    with pytest.raises(ValueError, match="cannot be represented"):
        t._inverse_transform(X)


@pytest.mark.skipif(
    not run_test_for_class(LogTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"scale": 0},
        {"scale": 0.0},
        {"scale": float("nan")},
        {"scale": float("inf")},
        {"scale": float("-inf")},
        {"scale": True},
        {"scale": np.bool_(False)},
        {"scale": "1"},
        {"offset": float("nan")},
        {"offset": float("inf")},
        {"offset": float("-inf")},
        {"offset": True},
        {"offset": np.bool_(True)},
        {"offset": "0"},
    ],
)
def test_log_transformer_invalid_params_raise(kwargs):
    """Test LogTransformer rejects zero scale and non-finite or bool parameters."""
    y = load_airline()
    with pytest.raises(ValueError):
        LogTransformer(**kwargs)

    t = LogTransformer()
    with pytest.raises(ValueError):
        t.set_params(**kwargs)

    t = LogTransformer().fit(y)
    for key, val in kwargs.items():
        setattr(t, key, val)
    with pytest.raises(ValueError):
        t.transform(y)
    with pytest.raises(ValueError):
        t.inverse_transform(y)
