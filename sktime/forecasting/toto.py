# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Implements ToTo forecaster."""

# This product includes software developed at Datadog, Copyright 2025 Datadog, Inc.

__author__ = [
    "JATAYU000",
    "bthecohen",
    "anna-monica",
    "vendettacoder",
    "clettieri",
    "abdulfatir",
    "EmaadKhwaja",
    "sdavtaker",
    "ViktoriyaZhukova",
    "rostami-dd",
    "chenghaoliu89",
    "dsask",
    "othmaneabou",
    "daniellekutner",
    "siddharth7113",
]
__all__ = ["TotoForecaster"]

import numpy as np
import pandas as pd
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.forecasting.base import BaseForecaster
from sktime.utils.singleton import (
    _multiton,
    _MultitonPretrainMixin,
)


class TotoForecaster(_MultitonPretrainMixin, BaseForecaster):
    """Toto foundation model forecaster for zero-shot forecasting.

    Direct interface to forecaster from DataDog/toto [1]_.

    Toto is a foundation model for multivariate time series forecasting with a focus on
    observability metrics. This model leverages innovative architectural designs to
    efficiently handle the high-dimensional, complex time series that are characteristic
    of observability data. Generate both point forecasts and uncertainty estimates using
    a Student-T mixture model. Support for variable prediction horizons and context
    lengths.

    Known-future exogenous variables ``X`` are supported via Toto's native
    exogenous mechanism: the columns of ``X`` are appended after the target
    channels as exogenous variates. When ``X`` is used, it must be supplied for
    every step of the forecast horizon, i.e. for all steps ``1 .. max(fh)`` ahead
    of the cutoff (no gaps), since Toto consumes the known future values at each
    autoregressive step.

    ``predict_proba`` returns an ``skpro`` ``Empirical`` distribution over the
    ``num_samples`` sample paths drawn by Toto, and ``predict_quantiles`` returns
    the quantiles of that distribution, i.e., the inverse of the empirical cdf of
    the samples, without interpolation between samples. Both require
    ``num_samples`` to be an integer, otherwise the ``capability:pred_int`` tag is
    set to ``False`` and the probabilistic methods raise an error.

    Parameters
    ----------
    num_samples : int
        Number of samples for probabilistic forecasting
    samples_per_batch : int, optional (default=1)
        Control memory usage during inference
    prediction_type : string, optional (default='median')
        Type of prediction to generate ('mean' or 'median').
    scale_factor_exponent : int, optional (default=10)
        Exponent for the scale factor used in the model.
    stabilize_with_global : boolean, optional (default=True)
        Whether to stabilize the model with global context.
    use_memory_efficient_attention : boolean, optional (default=True)
        Whether to use memory-efficient attention mechanisms using Xformers.
    model_path : string, optional (default='Datadog/Toto-Open-Base-1.0')
        Path to the Toto huggingface model.
    device : string, optional (default=None)
        Specifies the device on which to run the model on ('cpu' or 'cuda').

    References
    ----------
    .. [1] https://github.com/DataDog/toto

    Examples
    --------
    >>> from sktime.datasets import load_longley
    >>> from sktime.forecasting.toto import TotoForecaster
    >>> _, y = load_longley()
    >>> model = TotoForecaster()
    >>> model.fit(y)
    TotoForecaster()
    >>> forecast = model.predict(fh=[1,2,5])

    With known-future exogenous variables:

    >>> from sktime.forecasting.model_selection import temporal_train_test_split
    >>> X, y = load_longley()
    >>> y_train, _, X_train, X_test = temporal_train_test_split(y, X, test_size=3)
    >>> model = TotoForecaster()
    >>> model.fit(y_train, X=X_train)  # doctest: +SKIP
    TotoForecaster()
    >>> forecast = model.predict(fh=3, X=X_test)  # doctest: +SKIP
    """

    _tags = {
        "category": ["deep_learning", "foundation_model"],
        "y_inner_mtype": ["pd.DataFrame"],
        "X_inner_mtype": ["pd.DataFrame"],
        "capability:multivariate": True,
        "capability:exogenous": True,
        "requires-fh-in-fit": False,
        "X-y-must-have-same-index": True,
        "enforce_index_type": None,
        "capability:missing_values": False,
        "capability:insample": False,
        "capability:pred_int": True,
        "capability:pred_int:insample": False,
        "capability:non_contiguous_X": False,
        # contribution and dependency tags
        "authors": [
            "JATAYU000",
            "bthecohen",
            "anna-monica",
            "vendettacoder",
            "clettieri",
            "abdulfatir",
            "EmaadKhwaja",
            "sdavtaker",
            "ViktoriyaZhukova",
            "rostami-dd",
            "chenghaoliu89",
            "dsask",
            "othmaneabou",
            "daniellekutner",
            "siddharth7113",
        ],
        "maintainers": ["JATAYU000"],
        "python_version": ">= 3.10",
        # toto-ts pins numpy==1.26.4, but pyarrow>=26 needs numpy>=2
        "python_dependencies": [
            "torch>=2.5",
            "toto-ts>=0.1.3; platform_system != 'Windows' or python_version < '3.13'",
            "setuptools<82",
            "pyarrow<26",
        ],
        # numpy==1.26.4 (pinned by toto-ts) has no wheel for Python 3.13+, and the
        # MinGW source build on Windows segfaults on import. The marker on toto-ts
        # keeps it from being installed there, env_marker then skips the estimator.
        "env_marker": 'platform_system != "Windows" or python_version < "3.13"',
        # CI and test flags
        # -----------------
        "capability:pretrain": True,
        "tests:vm": True,  # run tests on own VM?
        "tests:specific": ["sktime.forecasting.tests.test_toto"],
    }

    def __init__(
        self,
        seed=None,
        num_samples: int = 1,
        samples_per_batch: int = 1,
        prediction_type: str = "median",
        scale_factor_exponent: int = 10,
        stabilize_with_global: bool = True,
        use_memory_efficient_attention: bool = False,
        model_path: str = "Datadog/Toto-Open-Base-1.0",
        device=None,
    ):
        self.model_path = model_path
        self.device = device
        self.num_samples = num_samples
        self.samples_per_batch = samples_per_batch
        self.use_memory_efficient_attention = use_memory_efficient_attention
        if self.use_memory_efficient_attention:
            if _check_soft_dependencies("xformers", severity="warning"):
                self.set_tags(python_dependencies=["torch", "xformers", "accelerate"])
            else:
                raise ImportError(
                    """
                    xformers is required for memory efficient attention.
                    Refer to https://github.com/facebookresearch/xformers
                    """
                )
        self.stabilize_with_global = stabilize_with_global
        self.scale_factor_exponent = scale_factor_exponent
        self.prediction_type = prediction_type
        if prediction_type not in ["mean", "median"]:
            raise ValueError("prediction_type must be either 'mean' or 'median'")

        self.seed = seed
        self._seed = np.random.randint(0, 2**31) if seed is None else seed
        self._multiton_key = None
        self._device = device if device is not None else "cpu"
        super().__init__()

        # probabilistic forecasts are computed from the samples
        if self.num_samples is None:
            self.set_tags(**{"capability:pred_int": False})

    def _get_multiton_cache_class(self):
        """Return the Toto cache-entry class."""
        return _CachedTotoForecaster

    def _get_loading_param_key(self):
        """Return the Toto loading-param key."""
        return self._get_toto_key()

    def _get_multiton_cache_kwargs(self):
        """Return kwargs needed to construct a Toto cache entry."""
        return {
            "toto_kwargs": self._get_toto_kwargs(),
            "device": self._device,
        }

    def _get_multiton_model_attr(self):
        """Return the forecaster attribute holding the cached model."""
        return "forecaster_"

    def _get_multiton_cache_model_attr(self):
        """Return the cache-entry attribute holding the loaded forecaster."""
        return "forecaster"

    def _load_model(self):
        """Return the Toto inference forecaster for mixin detachment."""
        return self._load_forecaster()

    def _get_toto_key(self):
        """Get a unique key for the Toto model based on configuration parameters.

        This key is used by the _multiton decorator to ensure only one instance
        of a model with specific parameters exists.

        Returns
        -------
        tuple
            Unique identifier for this model configuration
        """
        kwargs = self._get_toto_kwargs()
        key = {
            **kwargs,
            "device": self._device,
        }
        return str(sorted(key.items()))

    def _get_toto_kwargs(self):
        """Get keyword arguments for the Toto model.

        Returns
        -------
        dict
            Keyword arguments for the Toto model.
        """
        return {
            "pretrained_model_name_or_path": self.model_path,
            "use_memory_efficient_attention": self.use_memory_efficient_attention,
            "stabilize_with_global": self.stabilize_with_global,
            "scale_factor_exponent": self.scale_factor_exponent,
        }

    def __getstate__(self):
        """Return state for pickling, handling unpickleable Toto model."""
        state = super().__getstate__()
        if "forecaster_" in state:
            state["forecaster_"] = None
        return state

    def __setstate__(self, state):
        """Restore state from the unpickled state dictionary."""
        super().__setstate__(state)

    def _fit(self, y, X=None, fh=None):
        """Fit forecaster to training data.

        private _fit containing the core logic, called from fit

        Writes to self:
            Sets fitted model attributes ending in "_".

        Parameters
        ----------
        y : sktime time series object
            guaranteed to be of a type in self.get_tag("y_inner_mtype")
            Time series to which to fit the forecaster.

            * if self.get_tag("capability:multivariate")==False:
              guaranteed to be univariate (e.g., single-column for DataFrame)
            * if self.get_tag("capability:multivariate")==True: no restrictions apply,
              the method should handle uni- and multivariate y appropriately

        fh : guaranteed to be ForecastingHorizon or None, optional (default=None)
            The forecasting horizon with the steps ahead to predict.
            Required (non-optional) here if self.get_tag("requires-fh-in-fit")==True
            Otherwise, if not passed in _fit, guaranteed to be passed in _predict
        X :  sktime time series object, optional (default=None)
            guaranteed to be of an mtype in self.get_tag("X_inner_mtype")
            Exogeneous time series to fit to.

        Returns
        -------
        self : reference to self
        """
        self._cur_y = y
        self._cur_X = X
        import torch
        from toto.data.util.dataset import MaskedTimeseries

        if self.device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.device
        if X is not None:
            combined = pd.concat([y, X], axis=1)
            self.input_series = torch.tensor(combined.values.T, dtype=torch.float32).to(
                self._device
            )
            self._num_exog_ = X.shape[1]
        else:
            self.input_series = torch.tensor(y.values.T, dtype=torch.float32).to(
                self._device
            )
            self._num_exog_ = 0

        self._n_targets_ = y.shape[1]
        self._id_mask = torch.zeros_like(self.input_series).to(self._device)
        self._padding_mask = torch.full_like(
            self.input_series, True, dtype=torch.bool
        ).to(self._device)

        # current model does not use these two variable, might be needed in future.
        self.timestamp_seconds = torch.zeros_like(self.input_series)
        self.time_interval_seconds = torch.full(
            (self.input_series.shape[0],), 60 * 15, dtype=torch.float32
        ).to(self._device)

        self._series = MaskedTimeseries(
            series=self.input_series,
            padding_mask=self._padding_mask,
            id_mask=self._id_mask,
            timestamp_seconds=self.timestamp_seconds,
            time_interval_seconds=self.time_interval_seconds,
            num_exogenous_variables=self._num_exog_,
        )

        # Load the model eagerly at fit-time so it is ready for predict.
        self.forecaster_ = self._load_forecaster()

        return self

    def _load_forecaster(self):
        """Load or retrieve the Toto inference forecaster from the multiton cache.

        If the forecaster is already loaded on this instance, returns it directly.
        Otherwise, loads from the multiton cache (or creates a new one).

        The model is never stored directly on the instance to avoid pickling
        issues with the underlying PyTorch backbone.  The multiton-backed
        :class:`_CachedTotoForecaster` ensures each unique configuration is
        loaded only once regardless of how many ``fit`` / ``predict`` calls
        are made.  After ``_pretrain``, the cache entry is updated in-place
        with the fine-tuned model, so subsequent calls return that model.

        Returns
        -------
        forecaster : toto.inference.forecaster.TotoForecaster
            The ready-to-use Toto inference forecaster.
        """
        if hasattr(self, "forecaster_") and self.forecaster_ is not None:
            return self.forecaster_

        forecaster = _CachedTotoForecaster(
            key=self._get_unique_key(),
            toto_kwargs=self._get_toto_kwargs(),
            device=self._device,
        ).load_from_checkpoint()
        self.forecaster_ = forecaster
        return forecaster

    def _pretrain(self, y, X=None, fh=None):
        """Fine-tune Toto on panel/hierarchical data.

        private _pretrain containing the core logic, called from pretrain

        Writes to self:
            Sets pretrained model attributes ending in ``"_"``.


        Parameters
        ----------
        y : pd.DataFrame with MultiIndex (guaranteed Panel or Hierarchical)
            Panel or hierarchical time series data to pretrain on.
            The last index level is time; all other levels identify instances.
        X : pd.DataFrame, optional (default=None)
            Exogenous time series (currently unused).
        fh : ForecastingHorizon or None, optional (default=None)
            Forecasting horizon (currently unused during pretraining).

        Returns
        -------
        self : reference to self

        References
        ----------
        .. [2] TotoForFinetuning Lightning module:
               https://github.com/DataDog/toto/blob/main/toto/model/lightning_module.py
        .. [3] FinetuneDataModule:
               https://github.com/DataDog/toto/blob/main/toto/data/datamodule/finetune_datamodule.py
        """
        import torch
        from lightning.pytorch import Trainer
        from toto.data.datamodule.finetune_datamodule import FinetuneDataModule
        from toto.inference.forecaster import TotoForecaster as _TotoInference
        from toto.model.lightning_module import TotoForFinetuning
        from toto.model.toto import Toto

        if self.device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.device

        # Load base pre-trained backbone
        toto_base = Toto.from_pretrained(**self._get_toto_kwargs())
        toto_base.to(self._device)
        patch_size = getattr(toto_base.model.patch_embed, "patch_size", 16)

        # Determine min length of series to adapt context and prediction horizons
        instance_levels = list(range(y.index.nlevels - 1))
        groupby_level = (
            instance_levels[0] if len(instance_levels) == 1 else instance_levels
        )
        min_len = min(len(group) for _, group in y.groupby(level=groupby_level))

        # Adjust for short series (especially for tests)
        prediction_horizon = min(64, max(1, min_len // 3))
        max_context_length = min(512, max(1, min_len - prediction_horizon))
        max_steps = 1000 if min_len >= 100 else 1

        lightning_module = TotoForFinetuning(
            pretrained_backbone=toto_base.model,
            val_prediction_len=prediction_horizon,
        )
        lightning_module.to(self._device)

        # Convert panel/hierarchical y into a HuggingFace Dataset
        import datasets as hfds
        import numpy as np

        records = []
        for _, group in y.groupby(level=groupby_level):
            time_index = group.index.get_level_values(-1)
            timestamps = [str(t) for t in time_index]
            n = len(time_index)

            # One record per column (variate) so each series is univariate
            for col in group.columns:
                values = group[col].to_numpy(dtype=np.float64)
                records.append(
                    {
                        "timestamp": timestamps,
                        "target": values,
                        # feat_dynamic_real is required by transform_fev_dataset;
                        # supply a zero-filled placeholder.
                        "feat_dynamic_real": np.zeros(n, dtype=np.float64),
                    }
                )

        if not records:
            raise ValueError("No series found in y after grouping by instance levels.")
        hf_dataset = hfds.Dataset.from_list(records).with_format("numpy")

        dm = FinetuneDataModule(
            dataset=hf_dataset,
            max_context_length=max_context_length,
            prediction_horizon=prediction_horizon,
            patch_size=patch_size,
            train_batch_size=4,
            val_batch_size=1,
            num_workers=0,
        )

        accelerator = "gpu" if self._device == "cuda" else "cpu"
        trainer = Trainer(
            max_steps=max_steps,
            enable_progress_bar=True,
            accelerator=accelerator,
            devices=1,
        )

        # Toto's GluonTSDatasetView enforces a strict minimum length for training:
        # train_length >= 3 * patch_size AND test_length >= prediction_horizon
        # If the input series is too short (e.g. sktime dummy test data of length 10),
        # skip finetuning to avoid an AssertionError.
        min_required_len = 3 * patch_size + prediction_horizon
        if min_len > min_required_len:
            trainer.fit(lightning_module, datamodule=dm)
        else:
            import warnings

            warnings.warn(
                f"Series length {min_len} is too short for Toto pretraining "
                f"(requires > {min_required_len}). Skipping finetuning step."
            )

        # Push the fine-tuned model into the multiton cache so that
        # _load_forecaster() returns it on all subsequent fit/predict calls.
        lightning_module.model.eval()
        cached = _CachedTotoForecaster(
            key=self._get_unique_key(),
            toto_kwargs=self._get_toto_kwargs(),
            device=self._device,
        )
        self._multiton_entry = cached
        cached.forecaster = _TotoInference(lightning_module.model)
        self.forecaster_ = cached.forecaster

        # Record the device as a picklable pretrained attribute
        self.pretrain_device_ = self._device

    def _predict(self, fh, X=None):
        """Forecast time series at future horizon.

        private _predict containing the core logic, called from predict

        State required:
            Requires state to be "fitted".

        Accesses in self:
            Fitted model attributes ending in "_"
            self.cutoff

        Parameters
        ----------
        fh : guaranteed to be ForecastingHorizon or None, optional (default=None)
            The forecasting horizon with the steps ahead to predict.
            If not passed in _fit, guaranteed to be passed here
        X : sktime time series object, optional (default=None)
            guaranteed to be of an mtype in self.get_tag("X_inner_mtype")
            Exogeneous time series for the forecast

        Returns
        -------
        y_pred : sktime time series object
            should be of the same type as seen in _fit, as in "y_inner_mtype" tag
            Point predictions
        """
        import torch

        prediction_length = max(fh.to_relative(self._cutoff))

        future_exog = self._build_future_exog(X, prediction_length)

        forecaster = _CachedTotoForecaster(
            key=self._get_unique_key(),
            toto_kwargs=self._get_toto_kwargs(),
            device=self._device,
        ).load_from_checkpoint()

        torch.manual_seed(self._seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self._seed)

        forecast = forecaster.forecast(
            self._series,
            prediction_length=prediction_length,
            num_samples=self.num_samples,
            samples_per_batch=self.samples_per_batch,
            future_exogenous_variables=future_exog,
        )
        if self.prediction_type.lower() == "median":
            all_predictions = forecast.median.cpu().squeeze(0).numpy().T
        else:
            all_predictions = forecast.mean.cpu().squeeze(0).numpy().T

        all_predictions = all_predictions[:, : self._n_targets_]
        pred_index = fh.to_absolute(self._cutoff)._values
        relative_indices = fh.to_relative(self._cutoff) - 1
        selected_predictions = all_predictions[relative_indices]

        y_pred = pd.DataFrame(
            selected_predictions, index=pred_index, columns=self._cur_y.columns
        )
        return y_pred

    def _predict_quantiles(self, fh, X, alpha):
        """Compute/return prediction quantiles for a forecast.

        private _predict_quantiles containing the core logic,
            called from predict_quantiles and possibly predict_interval

        State required:
            Requires state to be "fitted".

        Accesses in self:
            Fitted model attributes ending in "_"
            self.cutoff

        Parameters
        ----------
        fh : guaranteed to be ForecastingHorizon
            The forecasting horizon with the steps ahead to predict.
        X :  sktime time series object, optional (default=None)
            guaranteed to be of an mtype in self.get_tag("X_inner_mtype")
            Exogeneous time series for the forecast
        alpha : list of float (guaranteed not None and floats in [0,1] interval)
            A list of probabilities at which quantile forecasts are computed.

        Returns
        -------
        quantiles : pd.DataFrame
            Column has multi-index: first level is variable name from y in fit,
                second level being the values of alpha passed to the function.
            Row index is fh, with additional (upper) levels equal to instance levels,
                    from y seen in fit, if y_inner_mtype is Panel or Hierarchical.
            Entries are quantile forecasts, for var in col index,
                at quantile probability in second col index, for the row index.
        """
        samples, pred_index = self._predict_samples(fh, X)
        n_samples = samples.shape[-1]

        # inverse empirical cdf, same as the Empirical quantiles in _predict_proba,
        # including the cumulative sum of weights used there
        cum_weights = np.cumsum(np.full(n_samples, 1 / n_samples))
        quantile_ix = np.searchsorted(cum_weights, np.asarray(alpha))
        quantile_ix = np.minimum(quantile_ix, n_samples - 1)
        quantile_values = np.sort(samples, axis=-1)[:, :, quantile_ix]

        # (variable, fh step, alpha) -> rows fh step, columns (variable, alpha)
        quantile_values = quantile_values.transpose(1, 0, 2)
        quantile_values = quantile_values.reshape(len(pred_index), -1)
        cols_idx = pd.MultiIndex.from_product([self._cur_y.columns, alpha])
        return pd.DataFrame(quantile_values, index=pred_index, columns=cols_idx)

    def _predict_proba(self, fh, X=None, marginal=True):
        """Compute/return fully probabilistic forecasts.

        private _predict_proba containing the core logic,
            called from predict_proba and probabilistic prediction methods

        State required:
            Requires state to be "fitted".

        Accesses in self:
            Fitted model attributes ending in "_"
            self.cutoff

        Parameters
        ----------
        fh : guaranteed to be ForecastingHorizon
            The forecasting horizon with the steps ahead to predict.
        X : sktime time series object, optional (default=None)
            guaranteed to be of an mtype in self.get_tag("X_inner_mtype")
            Exogeneous time series for the forecast
        marginal : bool, optional (default=True)
            whether returned distribution is marginal by time index

        Returns
        -------
        pred_dist : skpro Empirical distribution
            empirical distribution over the Toto sample paths
            if marginal=True, will be marginal distribution by time point
            if marginal=False, will be joint over time points
        """
        from skpro.distributions import Empirical

        samples, pred_index = self._predict_samples(fh, X)
        n_vars, n_steps, n_samples = samples.shape

        # (variable, fh step, sample) -> rows (sample, fh step), one column per var
        sample_index = pd.MultiIndex.from_product([range(n_samples), pred_index])
        values = samples.transpose(2, 1, 0).reshape(n_samples * n_steps, n_vars)
        spl = pd.DataFrame(values, index=sample_index, columns=self._cur_y.columns)

        return Empirical(spl, time_indep=marginal)

    def _predict_samples(self, fh, X=None):
        """Draw Toto sample paths for the forecasting horizon.

        Shared by ``_predict_quantiles`` and ``_predict_proba``, so that both use
        the same seeded samples.

        Parameters
        ----------
        fh : guaranteed to be ForecastingHorizon
            The forecasting horizon with the steps ahead to predict.
        X : pd.DataFrame or None
            Future exogenous values passed to ``predict``.

        Returns
        -------
        samples : np.ndarray of shape (n_variables, len(fh), num_samples)
            sample paths of the target variables, at the steps in ``fh``
        pred_index : absolute index of the forecast
        """
        import torch

        if self.num_samples is None:
            raise ValueError(
                "TotoForecaster needs num_samples to be an integer for "
                "probabilistic forecasts, but found num_samples=None."
            )

        prediction_length = max(fh.to_relative(self._cutoff))

        future_exog = self._build_future_exog(X, prediction_length)

        forecaster = _CachedTotoForecaster(
            key=self._get_unique_key(),
            toto_kwargs=self._get_toto_kwargs(),
            device=self._device,
        ).load_from_checkpoint()

        torch.manual_seed(self._seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self._seed)

        forecast = forecaster.forecast(
            self._series,
            prediction_length=prediction_length,
            num_samples=self.num_samples,
            samples_per_batch=self.samples_per_batch,
            future_exogenous_variables=future_exog,
        )

        # (batch, variate, time, sample), exogenous variates come after targets
        samples = forecast.samples.cpu().numpy()[0, : self._n_targets_]
        relative_indices = fh.to_relative(self._cutoff) - 1
        samples = samples[:, relative_indices, :]
        pred_index = fh.to_absolute(self._cutoff)._values

        return samples, pred_index

    def _build_future_exog(self, X, prediction_length):
        """Build the future exogenous tensor for Toto's ``forecast`` call.

        Toto rolls out a contiguous block of ``prediction_length`` steps and, for
        each step, replaces the exogenous channels with the known future values.
        It therefore needs ``X`` for **every** step ``1 .. prediction_length``
        ahead of the cutoff, shaped ``(batch, num_exogenous, future_time_steps)``.

        Parameters
        ----------
        X : pd.DataFrame or None
            Future exogenous values passed to ``predict``.
        prediction_length : int
            Number of contiguous steps Toto will forecast.

        Returns
        -------
        torch.Tensor or None
            Tensor of shape ``(1, num_exogenous, prediction_length)`` if the
            forecaster was fitted with exogenous variables, else ``None``.
        """
        if self._num_exog_ == 0:
            return None

        import torch

        from sktime.forecasting.base import ForecastingHorizon

        if X is None:
            raise ValueError(
                "TotoForecaster was fitted with exogenous variables X, so X must "
                "also be passed to predict, covering the full forecast horizon."
            )

        # contiguous absolute index for steps 1 .. prediction_length
        full_fh = ForecastingHorizon(range(1, prediction_length + 1), is_relative=True)
        future_index = full_fh.to_absolute(self._cutoff)._values

        # align user X onto every step Toto rolls through; gaps become NaN
        X_future = X.reindex(future_index)
        if X_future.isnull().values.any():
            raise ValueError(
                "TotoForecaster requires exogenous X for every step in the "
                "forecast horizon. Provide X covering all steps from 1 to "
                f"{prediction_length} ahead of the cutoff (no gaps)."
            )

        # shape (time, n_exog) -> (n_exog, time) -> (1, n_exog, time)
        future_exog = (
            torch.tensor(X_future.values.T, dtype=torch.float32)
            .unsqueeze(0)
            .to(self._device)
        )
        return future_exog

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.
            There are currently no reserved values for forecasters.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
            `create_test_instance` uses the first (or only) dictionary in `params`
        """
        test_params = [
            {"num_samples": 2, "samples_per_batch": 1, "prediction_type": "median"},
            {"num_samples": 1, "samples_per_batch": 1, "prediction_type": "mean"},
        ]

        return test_params


@_multiton
class _CachedTotoForecaster:
    """Cached Toto forecaster.

    Toto is a zero-shot model and immutable, hence there will not be
    any side effects of sharing the same instance across multiple uses.
    This caching mechanism uses the _multiton decorator to ensure
    that models with the same configuration are reused, preventing
    duplicate models in memory when handling multivariate data.
    """

    def __init__(self, key, toto_kwargs, device):
        self.key = key
        self.toto_kwargs = toto_kwargs
        self.device = device
        self.forecaster = None

    def load_from_checkpoint(self):
        if self.forecaster is not None:
            return self.forecaster

        from toto.inference.forecaster import TotoForecaster
        from toto.model.toto import Toto

        toto_model = Toto.from_pretrained(**self.toto_kwargs)
        toto_model.to(self.device)
        self.forecaster = TotoForecaster(toto_model.model)

        return self.forecaster
