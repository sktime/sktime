# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for SundialForecaster probabilistic API."""

import gc

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_estimator_deps

from sktime.forecasting.sundial import SundialForecaster
from sktime.utils._testing.hierarchical import _make_hierarchical
from sktime.utils._testing.series import _make_series

pytestmark = pytest.mark.skipif(
    not _check_estimator_deps(SundialForecaster, severity="none"),
    reason="torch, transformers, and skpro required for Sundial probabilistic tests",
)


@pytest.mark.parametrize(
    "alpha",
    [
        [0.1, 0.5, 0.9],
        [0.25, 0.75],
        [0.001, 0.999],
    ],
)
def test_sundial_predict_proba_empirical_consistency(alpha):
    """Sundial predict_proba returns Empirical with consistent quantiles."""
    from skpro.distributions.empirical import Empirical

    params = SundialForecaster.get_test_params()[0]
    forecaster = SundialForecaster(**params)
    y = pd.DataFrame({"y": np.arange(10, dtype=float)})
    fh = [1, 2, 3]

    forecaster.fit(y, fh=fh)

    pred_dist = forecaster.predict_proba(fh=fh)
    assert isinstance(pred_dist, Empirical)

    quantiles_from_predict = forecaster.predict_quantiles(fh=fh, alpha=alpha)
    quantiles_from_proba = pred_dist.quantile(alpha=alpha)
    np.testing.assert_allclose(quantiles_from_predict, quantiles_from_proba)


def test_sundial_pretrain_does_not_mutate_zero_shot_model(tmp_path):
    """Pretraining one Sundial instance does not change another instance."""
    import torch

    params = SundialForecaster.get_test_params()[0]
    params["training_args"] = {
        "output_dir": tmp_path,
        "max_steps": 5,
        "learning_rate": 1e-2,
        "report_to": "none",
        "use_cpu": True,
    }

    y = _make_series(n_timepoints=60)
    y_panel = _make_hierarchical(
        hierarchy_levels=(4,),
        min_timepoints=60,
        max_timepoints=60,
        n_columns=1,
    )

    zero_shot = SundialForecaster(**params).fit(y, fh=[1, 2, 3])
    torch.manual_seed(0)
    pred_before = zero_shot.predict()

    pretrained = SundialForecaster(**params).pretrain(y_panel)

    torch.manual_seed(0)
    assert zero_shot.predict().equals(pred_before)
    assert pretrained.model_ is not zero_shot.model_


def test_sundial_detached_models_are_released():
    """Repeated detachment keeps only one private Sundial model alive."""

    def count_models():
        gc.collect()
        return sum(
            type(obj).__name__ == "SundialForPrediction" for obj in gc.get_objects()
        )

    params = SundialForecaster.get_test_params()[0]
    params["config"] = {**params["config"], "num_hidden_layers": 2}
    params["device"] = "cpu"
    params["validation_split"] = None

    model_count_before = count_models()
    forecaster = SundialForecaster(**params)
    with pytest.warns(UserWarning, match="Initializing Sundial from config"):
        for _ in range(3):
            forecaster._detach_pretrained_multiton()

    assert count_models() == model_count_before + 2

    del forecaster
    assert count_models() == model_count_before + 1


def test_sundial_pretrained_save_load_preserves_predictions(tmp_path):
    """Saving and loading a pretrained forecaster restores its detached model."""
    import torch

    from sktime.base import load

    params = SundialForecaster.get_test_params()[0]
    params["training_args"] = {
        "output_dir": tmp_path,
        "max_steps": 5,
        "learning_rate": 1e-2,
        "report_to": "none",
        "use_cpu": True,
    }

    y = _make_series(n_timepoints=60)
    y_panel = _make_hierarchical(
        hierarchy_levels=(4,),
        min_timepoints=60,
        max_timepoints=60,
        n_columns=1,
    )
    pretrained = SundialForecaster(**params).pretrain(y_panel).fit(y, fh=[1, 2, 3])

    torch.manual_seed(0)
    expected = pretrained.predict()

    restored = load(pretrained.save())

    torch.manual_seed(0)
    assert restored.predict().equals(expected)
    assert restored.model_ is restored._multiton_entry.model_
    assert restored._multiton_key == restored._multiton_entry.key
