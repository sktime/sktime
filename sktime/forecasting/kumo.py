# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

"""Implements NVIDIA Kumo Forecast forecaster."""

__all__ = ["KumoForecaster"]

import json
import warnings

import pandas as pd

from sktime.forecasting.base import BaseForecaster
from sktime.utils.singleton import _multiton


def _resolve_device(device):
    """Resolve PyTorch device string, defaulting ``None`` to ``"cpu"``."""
    if device is None:
        return "cpu"
    if device != "auto":
        return device

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class KumoForecaster(BaseForecaster):
    """Interface to NVIDIA Kumo Forecast zero-shot forecaster.

    Kumo Forecast (formerly NV-Tesseract Forecasting) is an Apache-2.0
    pretrained time series foundation model developed by NVIDIA [1]_, [2]_,
    [3]_. It pairs a MOMENT-1-large Transformer encoder (~340M parameters,
    derived from Auton Lab's MIT-licensed MOMENT) with a pretrained linear
    forecasting head and optional cross-channel attention for multivariate
    series.

    This adapter supports zero-shot point forecasting for univariate and
    multivariate series, incremental context updates via ``update`` without
    reloading weights, and block-autoregressive rollout for horizons beyond the
    checkpoint's native 72-step forecast length (note that upstream's SDK
    validates horizons up to 512 steps, whereas this adapter permits arbitrary
    rollout lengths). Fine-tuning, probabilistic forecasts, and exogenous
    variables are not supported.

    When an input series is shorter than the model's context length
    (``seq_len=512`` for published checkpoints) but has at least ``patch_len``
    (8) observations, the series is left-padded with zeros and masked via
    ``input_mask`` so padded positions do not contribute to RevIN statistics,
    patch embeddings, or encoder attention. Series shorter than ``patch_len``
    raise a ``ValueError``.

    Pretrained weights on Hugging Face [3]_ are distributed under the
    permissive Apache-2.0 license, and can be downloaded without authentication.

    Parameters
    ----------
    model_path : str or None, default="nvidia/Kumo-Forecast"
        Hugging Face repository id, local directory, or local ``.pt``
        checkpoint file path. If ``None``, initializes a model with random
        weights from ``config`` without downloading (useful for testing).
    ckpt : str, default="run8_best_model_cr.pt"
        Checkpoint filename inside ``model_path`` when ``model_path`` is a
        Hugging Face repository id or local directory (e.g.
        ``"run8_best_model_cr.pt"`` with cross-channel attention or
        ``"moment_head_512_6hr.pt"`` for the channel-independent head).
        Checkpoint-locked architecture dimensions (``seq_len``,
        ``forecast_horizon``, ``patch_len``, ``d_model``,
        ``use_cross_channel``) are inferred automatically from the loaded
        checkpoint ``state_dict``.
    device : str or None, default=None
        PyTorch device string, e.g. ``"cpu"``, ``"cuda"``, ``"mps"``, or
        ``"auto"`` (selects CUDA, then MPS, then CPU). If ``None``, defaults
        to ``"cpu"``.
    revision : str or None, default=None
        Hugging Face Hub branch, tag, or commit SHA to pin the checkpoint.
    local_files_only : bool, default=False
        Whether to read only from the local Hugging Face cache without network
        access.
    config : dict or None, default=None
        Optional backbone configuration overrides passed to the vendored
        ``BackboneModel`` (primarily for ``model_path=None`` or custom
        checkpoints). Supported keys match the upstream configuration [1]_ and
        include ``seq_len``, ``patch_len``, ``patch_stride_len``, ``d_model``,
        ``forecast_horizon``, ``use_cross_channel``, ``cross_channel_heads``,
        ``cross_channel_dropout``, ``patch_dropout``, ``head_dropout``, and
        ``t5_config`` (a dict of ``transformers.T5Config`` overrides). For
        pretrained checkpoints, dimensions inferred from ``state_dict`` take
        precedence over ``config``.

    References
    ----------
    .. [1] https://github.com/NVIDIA/Kumo-TS
    .. [2] https://huggingface.co/blog/nvidia/kumo-forecast
    .. [3] https://huggingface.co/nvidia/Kumo-Forecast

    Examples
    --------
    Univariate forecast:

    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.kumo import KumoForecaster
    >>> from sktime.split import temporal_train_test_split
    >>> y = load_airline()
    >>> y_train, y_test = temporal_train_test_split(y)
    >>> forecaster = KumoForecaster()  # doctest: +SKIP
    >>> forecaster.fit(y_train)  # doctest: +SKIP
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP

    Multivariate forecast using cross-channel attention:

    >>> import pandas as pd
    >>> y_multi = pd.DataFrame(
    ...     {"a": range(1, 25), "b": range(25, 49)}, dtype="float64"
    ... )
    >>> forecaster = KumoForecaster(ckpt="run8_best_model_cr.pt")  # doctest: +SKIP
    >>> forecaster.fit(y_multi)  # doctest: +SKIP
    >>> y_pred = forecaster.predict(fh=[1, 2, 3])  # doctest: +SKIP
    """

    _tags = {
        "category": ["deep_learning", "foundation_model"],
        "authors": ["agautam478", "neptunel", "manikandan-ravikiran", "hasanfaesal"],
        # agautam478, neptunel, manikandan-ravikiran for NVIDIA/Kumo-TS
        "maintainers": ["hasanfaesal"],
        "python_dependencies": [
            "torch>=2.4.0",
            "transformers>=4.36.0",
            "huggingface_hub>=0.22.0",
        ],
        "capability:multivariate": True,
        "y_inner_mtype": "pd.DataFrame",
        "capability:exogenous": False,
        "requires-fh-in-fit": False,
        "capability:missing_values": False,
        "capability:insample": False,
        "capability:pred_int": False,
        "capability:pred_int:insample": False,
        "capability:update": True,
        "tests:vm": True,
        "tests:libs": ["sktime.libs.kumo_forecast"],
        "tests:specific": ["sktime.forecasting.tests.test_kumo"],
    }

    def __init__(
        self,
        model_path: str | None = "nvidia/Kumo-Forecast",
        ckpt: str = "run8_best_model_cr.pt",
        device: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        config: dict | None = None,
    ):
        self.model_path = model_path
        self.ckpt = ckpt
        self.device = device
        self.revision = revision
        self.local_files_only = local_files_only
        self.config = config
        self._model = None

        super().__init__()

    def __getstate__(self):
        """Return state for pickling, excluding the loaded PyTorch model."""
        state = self.__dict__.copy()
        state["_model"] = None
        return state

    def _get_cache_key(self, device):
        """Build deterministic multiton cache key for all loading arguments."""
        key = {
            "model_path": None if self.model_path is None else str(self.model_path),
            "ckpt": self.ckpt,
            "device": str(device),
            "revision": self.revision,
            "local_files_only": self.local_files_only,
            "config": json.dumps(self.config, sort_keys=True, default=str),
        }
        return str(sorted(key.items()))

    def _load_model(self):
        """Load or retrieve the cached Kumo forecasting backbone."""
        if getattr(self, "_model", None) is not None:
            return self._model

        if self.model_path is None:
            warnings.warn(
                "KumoForecaster initialized with `model_path=None`; using "
                "randomly initialized weights (intended for testing only).",
                UserWarning,
                stacklevel=2,
            )

        device = _resolve_device(self.device)
        self._model = _CachedKumo(
            key=self._get_cache_key(device),
            model_path=self.model_path,
            ckpt=self.ckpt,
            device=device,
            revision=self.revision,
            local_files_only=self.local_files_only,
            config=self.config,
        ).load()
        return self._model

    def _fit(self, y, X=None, fh=None):
        """Fit the forecaster to training data.

        Parameters
        ----------
        y : pd.DataFrame
            Target time series.
        X : pd.DataFrame, optional
            Exogenous covariates (ignored).
        fh : ForecastingHorizon, optional
            Forecasting horizon.

        Returns
        -------
        self
        """
        self._load_model()
        self._cur_y = y.copy()
        self._y_index_names = y.index.names
        return self

    def _update(self, y, X=None, update_params=True):
        """Update stored context with new observations without reloading weights.

        Parameters
        ----------
        y : pd.DataFrame
            New target observations.
        X : pd.DataFrame, optional
            Exogenous covariates (ignored).
        update_params : bool, default=True
            Unused; Kumo Forecast is zero-shot.

        Returns
        -------
        self
        """
        from sktime.datatypes import update_data

        expected_cols = self._cur_y.columns
        if len(expected_cols) == 1 and len(y.columns) == 1:
            # the name of a univariate series carries no information
            y = y.set_axis(expected_cols, axis=1)
        if set(y.columns) != set(expected_cols):
            raise ValueError(
                "Columns of `y` in `update` must match fit-time columns "
                f"{list(expected_cols)}, got {list(y.columns)}."
            )
        # Preserve fit-time column order across pandas versions where
        # update_data/combine_first sorts columns lexicographically.
        self._cur_y = update_data(self._cur_y, y).reindex(columns=expected_cols)
        return self

    def _predict(self, fh, X=None):
        """Forecast time series at future horizon.

        Parameters
        ----------
        fh : ForecastingHorizon
            Forecasting horizon.
        X : pd.DataFrame, optional
            Future exogenous covariates (ignored).

        Returns
        -------
        y_pred : pd.DataFrame
            Point forecasts corresponding to ``fh``.
        """
        from sktime.libs.kumo_forecast import Standardizer, forecast_series

        model = self._load_model()
        device = next(model.parameters()).device

        rel_fh = fh.to_relative(self.cutoff).to_numpy()
        horizon = int(rel_fh.max())
        step_indices = rel_fh - 1

        preds = forecast_series(
            model=model,
            values=self._cur_y.to_numpy(),
            horizon=horizon,
            standardizer=Standardizer.default(),
            device=device,
        )

        pred_df = pd.DataFrame(
            preds[step_indices],
            index=fh.to_absolute_index(self.cutoff),
            columns=self._cur_y.columns,
        )
        pred_df.index.names = self._y_index_names
        return pred_df

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        base_config = {
            "seq_len": 8,
            "patch_len": 2,
            "d_model": 8,
            "forecast_horizon": 4,
            "cross_channel_heads": 2,
            "t5_config": {
                "d_model": 8,
                "d_ff": 16,
                "d_kv": 4,
                "num_heads": 2,
                "num_layers": 1,
                "num_decoder_layers": 1,
                "vocab_size": 32,
            },
        }
        return [
            {
                "model_path": None,
                "device": "cpu",
                "config": {**base_config, "use_cross_channel": True},
            },
            {
                "model_path": None,
                "device": "cpu",
                "config": {**base_config, "use_cross_channel": False},
            },
        ]


@_multiton
class _CachedKumo:
    """Multiton-backed cache wrapper for a loaded Kumo Forecast backbone."""

    def __init__(
        self,
        key,
        model_path,
        ckpt,
        device,
        revision,
        local_files_only,
        config,
    ):
        self.key = key
        self.model_path = model_path
        self.ckpt = ckpt
        self.device = device
        self.revision = revision
        self.local_files_only = local_files_only
        self.config = config
        self.model = None

    def load(self):
        """Load the Kumo backbone once and return the cached eval-mode model."""
        if self.model is not None:
            return self.model

        from sktime.libs.kumo_forecast import load_model

        self.model = load_model(
            model_path=self.model_path,
            ckpt=self.ckpt,
            device=self.device,
            revision=self.revision,
            local_files_only=self.local_files_only,
            config=self.config,
        )
        return self.model
