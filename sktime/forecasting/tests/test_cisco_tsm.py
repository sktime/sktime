# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for CiscoTSMForecaster.

CiscoTSMForecaster has a restrictive dependency set,
which may cancel out with the matrix testing strategy.

Therefore, we call a check_estimator separately.
"""

import pytest

from sktime.forecasting.cisco_tsm import CiscoTSMForecaster
from sktime.tests.test_switch import run_test_for_class
from sktime.utils.dependencies import _check_soft_dependencies


@pytest.mark.skipif(
    not run_test_for_class(CiscoTSMForecaster),
    reason="run test only if softdeps are present",
)
def test_cisco_tsm_forecaster_predict_proba():
    """Verify that predict_proba is consistent with predict_quantiles."""
    import numpy as np
    import pandas as pd
    from skpro.distributions import HistogramQPD

    from sktime.forecasting.cisco_tsm import CiscoTSMForecaster

    # Create a simple test series
    y = pd.Series([10.0, 12.0, 15.0, 13.0, 20.0, 18.0, 22.0, 25.0, 23.0, 28.0])

    forecaster = CiscoTSMForecaster()
    forecaster.fit(y)

    fh = 2
    alpha = [0.1, 0.5, 0.9]

    # Predict quantiles directly
    q_direct = forecaster.predict_quantiles(fh=fh, alpha=alpha)

    # Predict probability and extract quantiles from the distribution
    pred_dist = forecaster.predict_proba(fh=fh)
    assert isinstance(pred_dist, HistogramQPD)
    q_from_proba = pred_dist.quantile(alpha)

    # Directly compare the outputs
    np.testing.assert_allclose(q_direct.values, q_from_proba.values, atol=1e-5)


def test_cisco_tsm_declares_timesfm_dependency():
    """``timesfm`` must be a declared soft dependency, see #12379.

    ``cisco_tsm`` imports ``timesfm`` at module level, but since
    cisco-tsm 1.0.4 it is only installed via the ``ctsm-v1`` extra.
    Declaring plain ``cisco-tsm`` therefore let the test switch run
    this estimator in environments without ``timesfm``, where it
    failed with a raw ``ModuleNotFoundError`` instead of skipping.
    """
    deps = CiscoTSMForecaster.get_class_tag("python_dependencies")

    assert "cisco-tsm[ctsm-v1]" in deps
    dep_names = [dep.split(">")[0].split("<")[0].split("=")[0] for dep in deps]
    assert "timesfm" in dep_names

    if not _check_soft_dependencies("timesfm", severity="none"):
        # without timesfm, the estimator must be skipped, not run and fail
        assert not run_test_for_class(CiscoTSMForecaster)


@pytest.mark.skipif(
    _check_soft_dependencies("cisco-tsm", "timesfm", "torch", severity="none"),
    reason="run test only if softdeps are absent",
)
def test_cisco_tsm_missing_deps_error_is_actionable():
    """Missing soft deps raise a clean error naming the install extra."""
    import pandas as pd

    y = pd.Series([10.0, 12.0, 15.0, 13.0, 20.0, 18.0, 22.0, 25.0, 23.0, 28.0])

    with pytest.raises(
        ModuleNotFoundError, match=r"timesfm|cisco-tsm\[ctsm-v1\]"
    ):
        CiscoTSMForecaster().fit(y)
