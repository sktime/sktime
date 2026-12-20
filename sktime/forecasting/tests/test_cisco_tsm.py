# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for CiscoTSMForecaster.

CiscoTSMForecaster has a restrictive dependency set,
which may cancel out with the matrix testing strategy.

Therefore, we call a check_estimator separately.
"""

import pytest

from sktime.forecasting.cisco_tsm import CiscoTSMForecaster
from sktime.tests.test_switch import run_test_for_class, run_test_module_changed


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


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.cisco_tsm"),
    reason="run test only incrementally (if requested)",
)
def test_cisco_tsm_dependency_tags():
    """Verify CTSM 1.0 dependency tags include pinned timesfm and Python bound."""
    from sktime.registry import deps

    expected_deps = {"cisco-tsm", "timesfm==1.3.0", "torch", "skpro>=2.14"}
    assert set(CiscoTSMForecaster.get_class_tag("python_dependencies")) == expected_deps
    assert CiscoTSMForecaster.get_class_tag("python_version") == ">=3.11,<3.12"
    assert set(deps("CiscoTSMForecaster")) == expected_deps


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.cisco_tsm"),
    reason="run test only incrementally (if requested)",
)
@pytest.mark.parametrize("timesfm_version", [None, "2.0.2"])
def test_cisco_tsm_missing_or_incompatible_timesfm_raises_soft_dep_error(
    monkeypatch, timesfm_version
):
    """Missing or incompatible timesfm should fail via sktime softdep checks."""
    from packaging.version import Version
    from skbase.utils.dependencies import _dependencies as skbase_deps

    fake_versions = {
        "cisco-tsm": Version("1.0.4"),
        "torch": Version("2.16.0"),
        "skpro": Version("2.16.0"),
        "timesfm": Version(timesfm_version) if timesfm_version is not None else None,
    }

    def _fake_get_pkg_version(package_name, case_sensitive=False):
        return fake_versions.get(package_name.lower())

    monkeypatch.setattr(skbase_deps, "_get_pkg_version", _fake_get_pkg_version)

    assert not skbase_deps._check_estimator_deps(CiscoTSMForecaster, severity="none")
    assert not skbase_deps._check_soft_dependencies(
        *CiscoTSMForecaster.get_class_tag("python_dependencies"),
        severity="none",
    )

    est = CiscoTSMForecaster()
    with pytest.raises(ModuleNotFoundError, match=r"timesfm==1\.3\.0"):
        est._load_model()


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.cisco_tsm"),
    reason="run test only incrementally (if requested)",
)
def test_cisco_tsm_ignore_deps_skips_timesfm_check():
    """ignore_deps=True clears dependency tags and returns the dummy model."""
    import numpy as np

    from sktime.forecasting.cisco_tsm import _DummyCiscoModel

    est = CiscoTSMForecaster(ignore_deps=True)
    assert est.get_tag("python_dependencies", raise_error=False) in ([], None)
    assert est.get_tag("python_version", raise_error=False) is None

    cloned = est.clone()
    assert cloned.get_tag("python_dependencies", raise_error=False) in ([], None)
    assert cloned.get_tag("python_version", raise_error=False) is None

    model = est._load_model()
    assert isinstance(model, _DummyCiscoModel)

    preds = model.forecast(
        np.array([10.0, 12.0, 15.0], dtype=np.float32), horizon_len=2
    )
    assert preds[0]["mean"].shape == (2,)
    assert sorted(preds[0]["quantiles"].keys()) == est._DEFAULT_QUANTILES
