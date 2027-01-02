# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for BaseParamFitter base class behaviour."""

__author__ = ["Khushi6767"]

import pytest

from sktime.param_est.base import BaseParamFitter
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(BaseParamFitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_none_X_raises_value_error_fixedparams():
    """Regression test, does not rely on the object_instance fixture.

    See TestAllParamFitters.test_fit_none_X_raises_value_error for the
    fixture-based version; this concrete case keeps coverage even if the
    generic fixture-based test is skipped.
    """
    from sktime.param_est.fixed import FixedParams

    f = FixedParams(param_dict={"a": 1})
    with pytest.raises(ValueError, match="X cannot be None"):
        f.fit(X=None)


@pytest.mark.skipif(
    not run_test_for_class(BaseParamFitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_none_X_raises_value_error_before_dep_check():
    """The X=None check must run before _check_estimator_deps.

    Otherwise an estimator with an unmet soft dependency (e.g. AcorrLjungbox
    needing statsmodels) raises ModuleNotFoundError for fit(X=None) instead of
    the intended ValueError, which is inconsistent with estimators that have
    all their dependencies installed. Reported by @sowmyadevalla on #12365.
    """
    from sktime.param_est.lag._acorrljungbox import AcorrLjungbox

    f = AcorrLjungbox()
    with pytest.raises(ValueError, match="X cannot be None"):
        f.fit(X=None)
