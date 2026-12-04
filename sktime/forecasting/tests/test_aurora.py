"""Tests for the Aurora forecaster."""

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.aurora import AuroraForecaster
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class(AuroraForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


class _FakeAuroraModel:
    """Deterministic stand-in for the Aurora model."""

    def eval(self):
        return self

    def generate(
        self,
        inputs,
        max_output_length,
        num_samples,
        **kwargs,
    ):
        import torch

        n_vars = inputs.shape[0]
        return torch.arange(
            n_vars * num_samples * max_output_length,
            dtype=torch.float32,
            device=inputs.device,
        ).reshape(n_vars, num_samples, max_output_length)


@pytest.mark.parametrize("n_vars", [1, 2])
def test_aurora_predict_proba_matches_predict_quantiles(monkeypatch, n_vars):
    """Empirical forecast quantiles match Aurora's public quantile predictions."""
    from skpro.distributions import Empirical

    monkeypatch.setattr(
        AuroraForecaster,
        "_load_model",
        lambda self: _FakeAuroraModel(),
    )
    if n_vars == 1:
        y = pd.Series(np.arange(12, dtype=float), name="target")
        varnames = ["target"]
    else:
        y = pd.DataFrame(
            {
                "left": np.arange(12, dtype=float),
                "right": np.arange(12, dtype=float) * 10,
            }
        )
        varnames = ["left", "right"]

    fh = [1, 2, 4]
    alpha = [0.1, 0.5, 0.9]
    forecaster = AuroraForecaster(num_samples=10, device="cpu").fit(y)

    pred_dist = forecaster.predict_proba(fh=fh)
    pred_quantiles = forecaster.predict_quantiles(fh=fh, alpha=alpha)

    assert isinstance(pred_dist, Empirical)
    assert list(pred_dist.columns) == varnames
    assert pred_dist.index.equals(pred_quantiles.index)
    np.testing.assert_allclose(
        pred_dist.quantile(alpha=alpha).to_numpy(),
        pred_quantiles.to_numpy(),
    )
