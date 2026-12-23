# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the vendored TempoPFN model."""

import pytest
from skbase.utils.dependencies import _check_soft_dependencies

pytestmark = pytest.mark.skipif(
    not _check_soft_dependencies("torch", "einops", "pandas>=2.2", severity="none"),
    reason="torch / einops / pandas>=2.2 not installed",
)


def test_tiny_model_forward():
    """Tiny model forecasts all quantiles, finite, despite a NaN in history."""
    import numpy as np
    import torch

    from sktime.libs.tempopfn.containers import BatchTimeSeriesContainer
    from sktime.libs.tempopfn.frequency import Frequency
    from sktime.libs.tempopfn.loading import tiny_tempopfn

    model = tiny_tempopfn()
    history = torch.randn(2, 50, 1)
    history[0, 10, 0] = float("nan")
    container = BatchTimeSeriesContainer(
        history_values=history,
        future_values=torch.zeros(2, 12, 1),
        start=[np.datetime64("2020-01-01")] * 2,
        frequency=[Frequency.D, Frequency.M],
    )

    with torch.no_grad():
        result = model(container)["result"]

    assert result.shape == (2, 12, 1, 9)
    assert torch.isfinite(result).all()
