# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Interface for IBM Granite PatchTST-FM time series foundation models."""

__author__ = ["aryamanDutta"]
__all__ = ["PatchTSTFMForecaster"]

import json
import uuid
import weakref

import numpy as np
import pandas as pd

from sktime.datatypes import update_data
from sktime.forecasting.base import BaseForecaster
from sktime.utils.singleton import _multiton

DEFAULT_MODEL_PATH = "ibm-granite/granite-timeseries-patchtst-fm-r2"
_LIVE_RANDOM_MODELS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def _resolve_device(device: str | None) -> str:
    """Resolve ``device='auto'`` or ``None`` to an available torch device."""
    import torch

    if device is None or device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
        return "cpu"
    return device


@_multiton
class _CachedPatchTSTFM:
    """Cached PatchTST-FM model shared across forecaster instances."""

    def __init__(
        self,
        key: str,
        model_path: str | None,
        revision: str | None,
        local_files_only: bool,
        config: dict | None,
        device: str,
        state_dict: dict | None = None,
        state_id: str | None = None,
    ):
        from huggingface_hub.errors import GatedRepoError
        from tsfm_public import PatchTSTFMConfig, PatchTSTFMForPrediction

        self.state_id = None
        if model_path is None:
            cfg = PatchTSTFMConfig(**dict(config or {}))
            self.model = PatchTSTFMForPrediction(cfg)
            if state_dict is not None:
                self.model.load_state_dict(state_dict, strict=True)
            self.state_id = state_id or uuid.uuid4().hex
            _LIVE_RANDOM_MODELS[self.state_id] = self
        else:
            kwargs = {"local_files_only": local_files_only}
            if revision is not None:
                kwargs["revision"] = revision
            try:
                self.model = PatchTSTFMForPrediction.from_pretrained(
                    model_path, **kwargs
                )
            except GatedRepoError as exc:
                raise ValueError(
                    f"Access to checkpoint {model_path!r} is gated on Hugging Face. "
                    "Accept the model terms on Hugging Face and authenticate with "
                    "`hf auth login` or set the `HF_TOKEN` environment variable."
                ) from exc

        self.model.to(device)
        # Eval mode is mandatory: conformer/transformer blocks contain dropout layers.
        self.model.eval()
        self.device = device


class PatchTSTFMForecaster(BaseForecaster):
    """Zero-shot forecaster wrapping IBM Granite PatchTST-FM via ``granite-tsfm``.

    PatchTST-FM is a patched time-series foundation model family built around
    masked reconstruction in channel-independent patch space with a 99-quantile
    output head and internal reversible instance normalization (RevIN). Both
    release generations share the ``PatchTSTFMForPrediction`` interface:

    - **r1** (``ibm-granite/granite-timeseries-patchtst-fm-r1``, Apache-2.0):
      20-layer Transformer backbone (~258M parameters, non-overlapping patches).
    - **r2** (``ibm-granite/granite-timeseries-patchtst-fm-r2``, dual-licensed
      Apache-2.0 / OpenMDW-1.0): 30-layer Conformer backbone (~385M parameters,
      overlapping strided patches with Hamming windowing and overlap-and-add
      output folding).

    Multivariate forecasting is channel-independent: each column of ``y`` is
    normalized via internal RevIN and forecast independently in a single
    batched forward pass, with no cross-channel interaction. Supported outputs
    include point forecasts (``predict``), probabilistic distributions
    (``predict_proba``), quantile forecasts (``predict_quantiles``), and
    prediction intervals (``predict_interval``). Missing observations
    (``NaN``) are passed through to the model's observed mask so missing past
    time points are imputed internally alongside forecasting.

    Fine-tuning is not supported: pretrained checkpoint weights remain frozen
    during ``fit``, which validates configuration, caches the model, and stores
    the trailing context window. Exogenous variables supplied via ``X`` are
    ignored and not used by the model (``capability:exogenous=False``).

    Parameters
    ----------
    model_path : str or None, default="ibm-granite/granite-timeseries-patchtst-fm-r2"
        Hugging Face model ID or local path to a pretrained PatchTST-FM
        checkpoint (for example
        ``"ibm-granite/granite-timeseries-patchtst-fm-r1"`` or
        ``"ibm-granite/granite-timeseries-patchtst-fm-r2"``).
        If ``None``, initializes a fresh model from ``PatchTSTFMConfig(**config)``
        without downloading pretrained weights (intended for testing or
        architectural experiments).
    context_length : int or None, default=None
        Maximum number of trailing historical observations passed to the model.
        If ``None``, uses as many trailing steps as fit within the model's
        configured context budget after accounting for the forecast horizon
        (up to ``model.config.context_length`` total tokens, typically 8192).
    revision : str or None, default=None
        Optional Hugging Face Hub branch, tag, or commit hash passed to
        ``from_pretrained`` when ``model_path`` is set.
    device : str or None, default="auto"
        Torch device string (for example ``"cpu"``, ``"cuda"``, ``"mps"``), or
        ``"auto"`` / ``None`` to select CUDA if available, otherwise MPS if
        available, otherwise CPU.
    local_files_only : bool, default=False
        Whether to restrict ``from_pretrained`` to locally cached files only.
    config : dict or None, default=None
        Optional keyword arguments forwarded to ``PatchTSTFMConfig`` when
        ``model_path=None``. Must be ``None`` when ``model_path`` is provided.

    Notes
    -----
    - **Probabilistic outputs**: ``predict`` returns the model's native mean
      point forecast (trapezoidal integration over its 99 quantile outputs);
      ``predict_quantiles`` interpolates requested probability levels linearly
      over the 99 native quantile levels ``[0.01, ..., 0.99]`` and clamps
      out-of-range levels to the boundary quantiles; ``predict_proba`` returns
      a ``skpro`` ``HistogramQPD`` with ``tails="mass"`` whose ``mean()``
      agrees with ``predict`` within float32 precision.
    - **Gated checkpoints**: If ``model_path`` points to a gated Hugging Face
      repository, access must first be granted by IBM / the repository owner on
      Hugging Face. Authenticate via ``hf auth login`` or the ``HF_TOKEN``
      environment variable (never hardcode tokens in source code). If loading
      fails due to missing access or credentials, loading raises ``ValueError``
      (wrapping ``GatedRepoError``) with authentication instructions.
    - **Dependencies**: ``granite-tsfm`` on PyPI requires ``>=3.11,<3.14``,
      ``transformers>=4.57.6,<6``, ``torch>=2.10,<2.12``,
      ``scikit-learn<1.8``, ``pandas>=2.3.3,<4``, and ``numpy<3``.

    References
    ----------
    .. [1] Wen et al., "Revisiting the Generic Transformer: Deconstructing a
       Strong Baseline for Time Series Foundation Models", arXiv:2602.06909.
    .. [2] https://github.com/ibm-granite/granite-tsfm
    .. [3] https://huggingface.co/ibm-granite/granite-timeseries-patchtst-fm-r2

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.patchtst_fm import PatchTSTFMForecaster
    >>> y = load_airline()
    >>> forecaster = PatchTSTFMForecaster()  # doctest: +SKIP
    >>> forecaster.fit(y, fh=[1, 2, 3])  # doctest: +SKIP
    >>> y_pred = forecaster.predict()  # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["aryamanDutta"],
        "maintainers": ["aryamanDutta"],
        "python_version": ">=3.11,<3.14",
        "python_dependencies": ["granite-tsfm>=0.3.9", "torch"],
        # estimator type
        # --------------
        "category": ["deep_learning", "foundation_model"],
        "y_inner_mtype": "pd.DataFrame",
        "X_inner_mtype": "pd.DataFrame",
        "capability:multivariate": True,
        "capability:exogenous": False,
        "capability:missing_values": True,
        "capability:pred_int": True,
        "capability:pred_int:insample": False,
        "capability:insample": False,
        "capability:update": True,
        "requires-fh-in-fit": False,
        # CI and test flags
        # -----------------
        "tests:vm": True,
        "tests:specific": ["sktime.forecasting.tests.test_patchtst_fm"],
        # shorthands
        "shorthands": {
            "patchtst_fm_r1": (
                "PatchTSTFMForecaster("
                'model_path="ibm-granite/granite-timeseries-patchtst-fm-r1")'
            ),
            "patchtst_fm_r2": (
                "PatchTSTFMForecaster("
                'model_path="ibm-granite/granite-timeseries-patchtst-fm-r2")'
            ),
        },
    }

    def __init__(
        self,
        model_path: str | None = DEFAULT_MODEL_PATH,
        context_length: int | None = None,
        revision: str | None = None,
        device: str = "auto",
        local_files_only: bool = False,
        config: dict | None = None,
    ):
        self.model_path = model_path
        self.context_length = context_length
        self.revision = revision
        self.device = device
        self.local_files_only = local_files_only
        self.config = config
        self._cached_model = None
        self._device = None
        self._serialized_state_dict = None
        self._serialized_state_id = None
        super().__init__()

    def _validate_params(self) -> None:
        if self.context_length is not None and (
            isinstance(self.context_length, bool)
            or not isinstance(self.context_length, int)
            or self.context_length <= 0
        ):
            raise ValueError(
                f"`context_length` must be a positive integer or None, "
                f"got {self.context_length!r}."
            )
        if self.model_path is not None and self.config is not None:
            raise ValueError("`config` can only be specified when `model_path=None`.")

    def _load_model(self):
        self._device = _resolve_device(self.device)
        config_key = (
            json.dumps(self.config, sort_keys=True) if self.config is not None else None
        )
        key_dict = {
            "model_path": self.model_path,
            "revision": self.revision,
            "local_files_only": self.local_files_only,
            "config": config_key,
            "device": self._device,
        }
        return _CachedPatchTSTFM(
            key=str(sorted(key_dict.items())),
            model_path=self.model_path,
            revision=self.revision,
            local_files_only=self.local_files_only,
            config=self.config,
            device=self._device,
        )

    def _ensure_model(self):
        if self._cached_model is not None:
            return self._cached_model
        if self.model_path is None and self._serialized_state_dict is not None:
            resolved_device = _resolve_device(self.device)
            live = _LIVE_RANDOM_MODELS.get(self._serialized_state_id)
            if live is not None and live.device == resolved_device:
                self._device = resolved_device
                self._cached_model = live
                self._serialized_state_dict = None
                return live
            self._device = resolved_device
            config_key = (
                json.dumps(self.config, sort_keys=True)
                if self.config is not None
                else None
            )
            key_dict = {
                "model_path": None,
                "revision": self.revision,
                "local_files_only": self.local_files_only,
                "config": config_key,
                "device": resolved_device,
                "state_id": self._serialized_state_id,
            }
            self._cached_model = _CachedPatchTSTFM(
                key=str(sorted(key_dict.items())),
                model_path=None,
                revision=self.revision,
                local_files_only=self.local_files_only,
                config=self.config,
                device=resolved_device,
                state_dict=self._serialized_state_dict,
                state_id=self._serialized_state_id,
            )
            self._serialized_state_dict = None
            return self._cached_model
        self._cached_model = self._load_model()
        return self._cached_model

    def __getstate__(self):
        """Return state for pickling or deep-copying.

        For pretrained checkpoints (``model_path`` is set), excludes
        ``_cached_model`` so weights reload lazily on demand without
        duplicating checkpoint payloads. For ``model_path=None``, serializes the
        CPU ``state_dict`` and state ID so restored instances produce matching
        predictions across fresh Python processes.
        """
        state = self.__dict__.copy()
        cached = state.get("_cached_model")
        state["_cached_model"] = None
        if self.model_path is None:
            if cached is not None:
                state["_serialized_state_id"] = getattr(cached, "state_id", None)
                state["_serialized_state_dict"] = {
                    k: v.detach().cpu() for k, v in cached.model.state_dict().items()
                }
        else:
            state["_serialized_state_id"] = None
            state["_serialized_state_dict"] = None
        return state

    def __setstate__(self, state):
        """Restore serialized estimator state."""
        self.__dict__.update(state)

    def _slice_context(
        self, y: pd.DataFrame, max_context: int | None = None
    ) -> pd.DataFrame:
        limit = max_context
        if self.context_length is not None:
            limit = (
                self.context_length
                if limit is None
                else min(limit, self.context_length)
            )
        if limit is not None and len(y) > limit:
            return y.iloc[-limit:].copy()
        return y.copy()

    def _fit(self, y, X, fh):
        """Validate configuration, load model into cache, and store context.

        Parameters
        ----------
        y : pd.DataFrame
            Target time series to fit.
        X : pd.DataFrame or None
            Ignored (model does not use exogenous features).
        fh : ForecastingHorizon
            Forecasting horizon (optional in fit).

        Returns
        -------
        self : PatchTSTFMForecaster
            Reference to self.
        """
        self._validate_params()
        # Clear any previously deserialized random weights before (re-)fitting.
        self._serialized_state_dict = None
        self._serialized_state_id = None
        # Always resolve via _load_model() in case set_params altered loading args;
        # _multiton makes unchanged reloads an O(1) dictionary lookup.
        cached = self._load_model()
        self._cached_model = cached
        self._context_y = self._slice_context(
            y, max_context=cached.model.config.context_length
        )
        return self

    def _update(self, y, X=None, update_params=True):
        """Extend historical context without reloading model weights.

        Parameters
        ----------
        y : pd.DataFrame
            New target observations.
        X : pd.DataFrame or None
            Ignored.
        update_params : bool, default=True
            Kept for API compatibility.

        Returns
        -------
        self : PatchTSTFMForecaster
            Reference to self.
        """
        cached = self._ensure_model()
        combined = update_data(self._context_y, y)
        self._context_y = self._slice_context(
            combined, max_context=cached.model.config.context_length
        )
        return self

    def _forecast_raw(self, fh):
        """Run single-pass inference and slice outputs onto ``fh``.

        Returns
        -------
        point_vals : np.ndarray, shape (n_fh, n_vars)
            Native point forecasts (mean estimated from quantile grid).
        levels : np.ndarray, shape (n_quantiles,)
            Model's native quantile levels.
        q_vals : np.ndarray, shape (n_vars, n_quantiles, n_fh)
            Quantile forecasts across the requested horizon steps.
        pred_index : pd.Index
            Absolute index corresponding to ``fh``.
        var_names : pd.Index
            Target column names from ``fit``.
        """
        import torch

        cached = self._ensure_model()
        model = cached.model
        cfg = model.config

        fh_rel = fh.to_relative(self.cutoff)
        steps = np.asarray(fh_rel.to_numpy(), dtype=int)
        max_step = int(np.max(steps))
        pred_index = fh.to_absolute_index(self.cutoff)

        # Match upstream minimum internal mask horizon buffer to guard against
        # negative context slice when max_step + padding reaches context_length.
        effective_mask_cont = (
            cfg.pretrain_mask_cont * 2
            if getattr(cfg, "randomize_cpm", False)
            else cfg.pretrain_mask_cont
        )
        fl = max(max_step, cfg.d_patch * max(effective_mask_cont, 2))
        if fl >= cfg.context_length:
            raise ValueError(
                f"Requested maximum horizon {max_step} requires internal horizon "
                f"buffer {fl}, which must be strictly smaller than model "
                f"context_length ({cfg.context_length})."
            )

        # Further trim context beyond _fit's cap because the horizon buffer fl
        # consumes part of the total model.config.context_length token window.
        ctx_df = self._slice_context(
            self._context_y, max_context=cfg.context_length - fl
        )
        var_names = ctx_df.columns

        # Build (batch=1, T, n_vars) tensor on model's device/dtype + observed mask.
        arr = ctx_df.to_numpy(dtype=np.float32, copy=True)
        past_values = (
            torch.from_numpy(arr)
            .unsqueeze(0)
            .to(device=model.device, dtype=model.dtype)
        )
        past_observed_mask = ~torch.isnan(past_values)

        with torch.no_grad():
            outputs = model(
                past_values=past_values,
                past_observed_mask=past_observed_mask,
                prediction_length=max_step,
                return_dict=True,
            )

        step_idx = steps - 1
        # prediction_outputs: (batch=1, max_step, n_vars) -> (n_fh, n_vars)
        point_vals = (
            outputs.prediction_outputs[0, step_idx, :]
            .detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        # quantile_outputs: (1, n_quantiles, max_step, n_vars) -> (n_vars, Q, n_fh)
        q_tensor = (
            outputs.quantile_outputs[0, :, step_idx, :].detach().float().cpu().numpy()
        )
        q_vals = np.transpose(q_tensor, (2, 0, 1)).astype(np.float64)
        levels = np.asarray(cfg.quantile_levels, dtype=np.float64)

        return point_vals, levels, q_vals, pred_index, var_names

    def _predict(self, fh, X=None):
        """Forecast time series values at future horizon ``fh``.

        Parameters
        ----------
        fh : ForecastingHorizon
            Forecasting horizon (out-of-sample).
        X : pd.DataFrame or None
            Ignored (model does not use exogenous features).

        Returns
        -------
        y_pred : pd.DataFrame
            Point forecasts (expected mean under the predicted quantile grid).
        """
        point_vals, _, _, pred_index, var_names = self._forecast_raw(fh)
        return pd.DataFrame(point_vals, index=pred_index, columns=var_names)

    # Note: BaseForecaster dispatches via keyword args (fh=fh, X=X, alpha=alpha),
    # intentionally overriding _PredictProbaMixin._predict_quantiles(alpha, **kwargs).
    def _predict_quantiles(self, fh, X, alpha):
        """Compute quantile forecasts via linear interpolation on the native grid.

        Requested levels outside the native ``[0.01, 0.99]`` grid are clamped to
        the boundary quantiles via ``np.interp``.

        Parameters
        ----------
        fh : ForecastingHorizon
            The forecasting horizon.
        X : pd.DataFrame or None
            Ignored.
        alpha : list of float
            Quantile probability levels in ``(0, 1)``.

        Returns
        -------
        quantiles : pd.DataFrame
            DataFrame with MultiIndex columns ``(variable, alpha)`` indexed by ``fh``.
        """
        _, levels, q_vals, pred_index, var_names = self._forecast_raw(fh)

        interpolated = np.apply_along_axis(
            lambda col: np.interp(alpha, levels, col), 1, q_vals
        )
        columns = pd.MultiIndex.from_product([var_names, alpha])
        values = interpolated.reshape(len(var_names) * len(alpha), -1).T
        return pd.DataFrame(values, index=pred_index, columns=columns)

    # Note: BaseForecaster dispatches via keyword args (fh=fh, X=X, marginal=...),
    # intentionally overriding _PredictProbaMixin._predict_proba.
    def _predict_proba(self, fh, X, marginal=True):
        """Compute probabilistic forecasts using ``skpro.distributions.HistogramQPD``.

        Uses ``tails="mass"``, placing residual tail probability (1% below q=0.01
        and 1% above q=0.99 for default 99-quantile models) as point masses at
        the outermost native quantiles.

        Parameters
        ----------
        fh : ForecastingHorizon
            The forecasting horizon.
        X : pd.DataFrame or None
            Ignored.
        marginal : bool, default=True
            Whether returned distribution is marginal over time steps.

        Returns
        -------
        pred_dist : skpro.distributions.HistogramQPD
            Predictive distribution indexed by ``fh`` matching ``_predict``.
        """
        from skpro.distributions import HistogramQPD

        _, levels, q_vals, pred_index, var_names = self._forecast_raw(fh)

        # q_vals is (n_vars, Q, n_fh); HistogramQPD expects index=(level, time)
        stacked = np.transpose(q_vals, (1, 2, 0)).reshape(
            len(levels) * len(pred_index), len(var_names)
        )
        row_index = pd.MultiIndex.from_product([levels, pred_index])
        data = pd.DataFrame(stacked, index=row_index, columns=var_names)
        return HistogramQPD(data, tails="mass")

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return lightweight offline test configurations for ``PatchTSTFMForecaster``.

        Uses ``model_path=None`` with tiny random configurations covering both
        r1-style Transformer blocks and r2-style overlapping Conformer blocks so
        that ordinary CI tests run without downloading pretrained checkpoints.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the parameter set.

        Returns
        -------
        params : list of dict
            List of initialization parameter dicts.
        """
        r1_style_cfg = {
            "context_length": 64,
            "prediction_length": 8,
            "d_patch": 4,
            "d_model": 16,
            "n_head": 2,
            "n_layer": 1,
            "pretrain_mask_cont": 2,
            "block_type": "transformer",
        }
        r2_style_cfg = {
            "context_length": 64,
            "prediction_length": 8,
            "d_patch": 4,
            "patch_stride": 2,
            "patch_loss_windowing": "hamming",
            "d_model": 16,
            "n_head": 2,
            "n_layer": 2,
            "pretrain_mask_cont": 2,
            "block_type": "conformer",
            "conv_kernel_size": [5, 3],
            "prehead_norm": True,
            "qkv_bias": False,
        }
        if parameter_set == "tests:vm":
            return [
                {
                    "model_path": "ibm-granite/granite-timeseries-patchtst-fm-r2",
                    "device": "cpu",
                },
                {
                    "model_path": "ibm-granite/granite-timeseries-patchtst-fm-r1",
                    "device": "cpu",
                },
            ]
        return [
            {
                "model_path": None,
                "config": r1_style_cfg,
                "device": "cpu",
            },
            {
                "model_path": None,
                "config": r2_style_cfg,
                "context_length": 48,
                "device": "cpu",
            },
        ]
