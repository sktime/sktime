# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Implements Chronos-3 forecaster."""

__all__ = ["Chronos3Forecaster"]

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from sktime.forecasting.base import BaseForecaster, ForecastingHorizon
from sktime.utils.singleton import _multiton


def _is_numeric_series(series):
    """Return True for numeric non-boolean Series (excluding Categoricals)."""
    return is_numeric_dtype(series) and not is_bool_dtype(series)


def _cast_non_numeric_to_object(X):
    """Convert non-numeric columns to object so categoricals survive update_data."""
    if X is None:
        return None
    non_num = [col for col in X.columns if not _is_numeric_series(X[col])]
    if not non_num:
        return X
    X = X.copy()
    for col in non_num:
        X[col] = X[col].astype(object)
    return X


class Chronos3Forecaster(BaseForecaster):
    """Interface to the Chronos-3 Zero-Shot Forecaster by Amazon Research.

    Chronos-3 is a family of pretrained encoder-only time series foundation
    models developed by Amazon for zero-shot forecasting (fine-tuning is not
    supported), available in five ungated sizes from ``amazon/chronos-3-tiny``
    to ``amazon/chronos-3-large`` under the Apache-2.0 license. It supports
    univariate, multivariate, and covariate-informed forecasting, with a
    context length of up to 32,768 steps (longer histories are truncated
    upstream) and 103 quantile levels from 0.001 to 0.999. The native forecast
    horizon is 1,024 steps; horizons beyond 1,024 are forecast autoregressively
    by unrolling quantiles unless ``limit_prediction_length=True`` is passed in
    ``predict_kwargs``. The official code and announcement are given at [1]_
    and [2]_.

    Chronos-3 outputs quantiles only (no separate mean head), so point
    forecasts returned by ``predict`` are the median (0.5 quantile) of the
    native quantile grid. Exogenous covariates ``X`` (numeric or categorical)
    passed in ``fit`` are treated as known-future covariates if also present in
    the predict-time ``X``, and as past-only covariates otherwise; predict-time
    ``X`` must cover every step from 1 through ``max(fh)``, not only the
    timestamps in ``fh``. Missing values in ``y`` and ``X`` are passed to the
    model as NaN, without imputation. Calling ``update`` extends the stored
    context without reloading pretrained weights. Only the last
    ``context_length`` steps are stored, unless ``X`` has categorical columns:
    these are encoded over the full history, so all of it is kept.

    Probabilistic forecasts via ``predict_quantiles``, ``predict_interval``,
    and ``predict_proba`` (returning an ``skpro`` ``HistogramQPD`` with
    ``tails="mass"``) are built from the native quantile grid
    ``model_pipeline.quantiles``. Like ``Chronos3Pipeline.predict_quantiles``,
    levels between adjacent native quantiles are linearly interpolated and
    levels outside the native grid are clamped to the nearest native quantile.

    Parameters
    ----------
    model_path : str, default="amazon/chronos-3-small"
        Hugging Face repository id or local checkpoint path for Chronos-3.
        Available sizes are ``amazon/chronos-3-tiny``, ``mini``, ``small``
        (CPU-friendly), and ``base``, ``large`` (GPU recommended).

    device_map : str, default="cpu"
        Device for inference, e.g. ``"cpu"``, ``"cuda"``, ``"mps"``, or
        ``"auto"`` (resolves to ``"cuda"`` when available, else ``"cpu"``).

    context_length : int or None, default=None
        Maximum number of recent history steps read by the model. ``None`` uses
        the model's native context length (32,768 steps).

    symmetric_averaging : bool, default=True
        If ``True``, averages each forecast with the negated forecast of the
        negated series, improving accuracy at up to 2x compute.

    context_upsampling : bool, default=True
        If ``True``, upsamples histories of at most 1,024 steps by 4x and
        averages the forecast back, improving accuracy on short histories at up
        to 4x compute.

    model_kwargs : dict or None, default=None
        Additional keyword arguments forwarded to
        ``Chronos3Pipeline.from_pretrained`` [1]_. Commonly used keys include:

        - ``"dtype"`` / ``"torch_dtype"`` : torch.dtype, optional
            Weight dtype. When omitted, upstream uses ``float32`` on CPU and
            the checkpoint's dtype (``float16``) on CUDA.
        - ``"revision"`` : str, optional
            Hugging Face Hub branch, tag, or commit SHA to pin the checkpoint.
        - ``"local_files_only"`` : bool, optional
            If ``True``, load only from local cache without network access.
        - ``"cache_dir"`` : str, optional
            Directory for caching downloaded Hugging Face files.
        - ``"token"`` : str or bool, optional
            Hugging Face Hub authentication token.

        Must not duplicate ``"pretrained_model_name_or_path"`` or
        ``"device_map"``.

    predict_kwargs : dict or None, default=None
        Additional keyword arguments forwarded to ``Chronos3Pipeline.predict``
        [1]_. Commonly used keys include:

        - ``"batch_size"`` : int, default=128
            Number of series per forward pass, counting each target and
            covariate as one series.
        - ``"limit_prediction_length"`` : bool, default=False
            If ``True``, raise when the horizon exceeds 1,024 steps instead of
            unrolling autoregressively.
        - ``"trend_differencing"`` : bool, default=False
            If ``True``, also forecast trending series from first differences
            and average with the level forecast. Upstream's ``predict_df``
            enables this for daily or coarser data, ``predict`` does not.
        - ``"clip_nonnegative"`` : bool, default=True
            If ``True``, clip forecasts at 0 for non-negative histories.
        - ``"snap_integers"`` : bool, default=True
            If ``True``, round forecasts for integer-valued histories.
        - ``"nan_context_fallback"`` : {"zero", None}, default="zero"
            Fallback when context is entirely missing.

        Must not duplicate ``"prediction_length"``, ``"context_length"``,
        ``"symmetric_averaging"``, or ``"context_upsampling"``.

    Attributes
    ----------
    model_pipeline : Chronos3Pipeline
        The underlying Chronos-3 pipeline used for forecasting.

    References
    ----------
    .. [1] https://github.com/amazon-science/chronos-forecasting
    .. [2] https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.chronos3 import Chronos3Forecaster
    >>> from sktime.split import temporal_train_test_split
    >>> y = load_airline()
    >>> y_train, y_test = temporal_train_test_split(y)
    >>> forecaster = Chronos3Forecaster("amazon/chronos-3-small")  # doctest: +SKIP
    >>> forecaster.fit(y_train)  # doctest: +SKIP
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    >>> y_quantiles = forecaster.predict_quantiles(  # doctest: +SKIP
    ...     fh=3, alpha=[0.1, 0.5, 0.9]
    ... )
    """

    _tags = {
        "category": ["deep_learning", "foundation_model"],
        "authors": ["abdulfatir", "shchur", "hasanfaesal"],
        "maintainers": ["hasanfaesal"],
        "python_dependencies": ["chronos-forecasting>=3.0.0,<4.0.0"],
        "capability:exogenous": True,
        "capability:categorical_in_X": True,
        "requires-fh-in-fit": False,
        "X-y-must-have-same-index": True,
        "capability:missing_values": True,
        "capability:pred_int": True,
        "capability:pred_int:insample": False,
        "y_inner_mtype": "pd.DataFrame",
        "X_inner_mtype": "pd.DataFrame",
        "capability:multivariate": True,
        "capability:insample": False,
        "capability:non_contiguous_X": False,
        "capability:update": True,
        "tests:vm": True,
        "tests:specific": ["sktime.forecasting.tests.test_chronos3"],
        # Shorthands for quick use
        # ------------------------
        "shorthands": {
            "chronos_3": (
                'Chronos3Forecaster(model_path="amazon/chronos-3-small", '
                'device_map="auto")'
            ),
            "chronos_3_tiny": (
                'Chronos3Forecaster(model_path="amazon/chronos-3-tiny", '
                'device_map="auto")'
            ),
            "chronos_3_mini": (
                'Chronos3Forecaster(model_path="amazon/chronos-3-mini", '
                'device_map="auto")'
            ),
            "chronos_3_small": (
                'Chronos3Forecaster(model_path="amazon/chronos-3-small", '
                'device_map="auto")'
            ),
            "chronos_3_base": (
                'Chronos3Forecaster(model_path="amazon/chronos-3-base", '
                'device_map="auto")'
            ),
            "chronos_3_large": (
                'Chronos3Forecaster(model_path="amazon/chronos-3-large", '
                'device_map="auto")'
            ),
        },
    }

    def __init__(
        self,
        model_path: str = "amazon/chronos-3-small",
        device_map: str = "cpu",
        context_length: int | None = None,
        symmetric_averaging: bool = True,
        context_upsampling: bool = True,
        model_kwargs: dict | None = None,
        predict_kwargs: dict | None = None,
    ):
        self.model_path = model_path
        self.device_map = device_map
        self.context_length = context_length
        self.symmetric_averaging = symmetric_averaging
        self.context_upsampling = context_upsampling
        self.model_kwargs = model_kwargs
        self.predict_kwargs = predict_kwargs
        self.model_pipeline = None

        super().__init__()

    def __getstate__(self):
        """Return state for pickling, excluding the unpickleable model pipeline."""
        state = self.__dict__.copy()
        state["model_pipeline"] = None
        return state

    def _get_pipeline_kwargs(self):
        device_map = self.device_map
        if device_map == "auto":
            import torch

            device_map = "cuda" if torch.cuda.is_available() else "cpu"
        return dict(
            pretrained_model_name_or_path=self.model_path,
            device_map=device_map,
            **(self.model_kwargs or {}),
        )

    def _get_predict_kwargs(self):
        return dict(
            context_length=self.context_length,
            symmetric_averaging=self.symmetric_averaging,
            context_upsampling=self.context_upsampling,
            **(self.predict_kwargs or {}),
        )

    def _load_pipeline(self):
        load_kwargs = self._get_pipeline_kwargs()
        key_kwargs = {
            k: "<redacted>" if k == "token" else v for k, v in load_kwargs.items()
        }
        key = str(sorted(key_kwargs.items()))
        return _CachedChronos3(key=key).load_from_checkpoint(load_kwargs)

    def _ensure_model_pipeline_loaded(self):
        """Reload model pipeline lazily after unpickling."""
        if self.model_pipeline is None and getattr(self, "_is_fitted", False):
            self.model_pipeline = self._load_pipeline()

    def _fit(self, y, X=None, fh=None):
        """Fit the forecaster to training data.

        Parameters
        ----------
        y : pd.DataFrame
            Target time series.
        X : pd.DataFrame, optional
            Exogenous covariates.
        fh : ForecastingHorizon, optional
            Forecasting horizon.

        Returns
        -------
        self
        """
        self.model_pipeline = self._load_pipeline()
        # stored, as update cannot ask the pipeline, which is dropped on pickling
        self._max_context = self.model_pipeline.model_context_length
        if self.context_length is not None:
            self._max_context = min(self._max_context, self.context_length)

        self._cur_y, self._cur_X = self._trim_history(y, _cast_non_numeric_to_object(X))
        self._y_index_names = y.index.names
        return self

    def _trim_history(self, y, X):
        """Drop the steps of y and X that are too old for the model to read."""
        # categoricals are encoded over all of y and X before upstream truncates,
        # so dropping old steps would change the forecasts
        has_categorical = X is not None and not all(
            _is_numeric_series(X[col]) for col in X.columns
        )
        if has_categorical or len(y) <= self._max_context:
            return y, X

        y = y.tail(self._max_context).copy()
        # DataFrame.copy leaves the index a view, which keeps the full one in memory
        y.index = y.index.copy(deep=True)
        # keep X ahead of y, update fills gaps in new X from it
        return y, None if X is None else X[X.index >= y.index[0]]

    def _update(self, y, X=None, update_params=True):
        """Update forecaster with new observations by extending stored context.

        Appends new observations to the stored target and exogenous history
        without reloading the pretrained pipeline, and drops steps that are too
        old for the model to read. Because Chronos-3 is zero-shot and has no
        trainable parameters, ``update_params`` has no effect: the stored context
        is always extended so it stays aligned with ``self.cutoff``.

        Parameters
        ----------
        y : pd.DataFrame
            New target observations to append to the context.
        X : pd.DataFrame, optional
            New exogenous observations. Must be provided if and only if ``X``
            was provided in ``fit``, with matching columns.
        update_params : bool, optional (default=True)
            Ignored; included for interface compatibility.

        Returns
        -------
        self
        """
        from sktime.datatypes import update_data

        if (self._cur_X is None) != (X is None):
            raise ValueError(
                "Exogenous X must either be provided in both fit and update, "
                "or omitted in both."
            )
        if X is not None and set(X.columns) != set(self._cur_X.columns):
            raise ValueError(
                "Update-time X columns must match fit-time X columns. "
                f"Expected {sorted(self._cur_X.columns)}, got {sorted(X.columns)}."
            )

        # combine_first sorts columns on pandas < 3 when orders differ
        y = update_data(self._cur_y, y).reindex(columns=self._get_varnames())
        if X is not None:
            X = update_data(self._cur_X, _cast_non_numeric_to_object(X))
        self._cur_y, self._cur_X = self._trim_history(y, X)

        return self

    def _run_forecast(self, fh, X=None):
        """Run Chronos-3 inference once and slice to the requested horizon.

        Parameters
        ----------
        fh : ForecastingHorizon
            Forecasting horizon.
        X : pd.DataFrame, optional
            Future exogenous covariates.

        Returns
        -------
        values : np.ndarray of shape (n_variates, n_quantiles, len(fh))
            Monotonically sorted quantile forecasts at the requested ``fh``
            steps.
        quantiles : list of float
            Sorted native quantile levels of the model.
        pred_index : pd.Index
            Absolute time index corresponding to ``fh``.
        """
        self._ensure_model_pipeline_loaded()

        fh_rel = fh.to_relative(self.cutoff)
        step_indices = fh_rel.to_numpy() - 1
        prediction_length = int(fh_rel.to_numpy().max())

        pred_index = fh.to_absolute_index(self.cutoff)
        pred_index.names = self._y_index_names

        input_dict = {"target": self._cur_y.to_numpy(dtype=np.float32).T}

        col_is_numeric = {}
        if self._cur_X is not None:
            past_X = self._cur_X.loc[self._cur_y.index]
            col_is_numeric = {
                col: _is_numeric_series(past_X[col]) for col in past_X.columns
            }
            input_dict["past_covariates"] = {
                col: past_X[col].to_numpy(
                    dtype=np.float32 if col_is_numeric[col] else object,
                    na_value=np.nan,
                )
                for col in past_X.columns
            }

        if X is not None:
            if self._cur_X is None:
                raise ValueError(
                    "X was provided in predict but not in fit. "
                    "Provide past covariate values in fit to use future covariates."
                )
            unknown = sorted(set(X.columns) - set(self._cur_X.columns))
            if unknown:
                raise ValueError(
                    "Prediction-time X contains columns not seen in fit-time X: "
                    f"{unknown}."
                )
            full_fh_index = ForecastingHorizon(
                range(1, prediction_length + 1), is_relative=True, freq=fh.freq
            ).to_absolute_index(self.cutoff)
            if full_fh_index.isin(X.index).all():
                future_X = X.loc[full_fh_index]
            elif (
                isinstance(X.index, pd.RangeIndex)
                and X.index.start == 0
                and X.index.step == 1
                and len(X) == prediction_length
            ):
                future_X = X
            else:
                raise ValueError(
                    "Prediction-time X is missing index values required by fh."
                )
            input_dict["future_covariates"] = {
                col: future_X[col].to_numpy(
                    dtype=np.float32 if col_is_numeric[col] else object,
                    na_value=np.nan,
                )
                for col in future_X.columns
            }

        pred_tensor = self.model_pipeline.predict(
            [input_dict],
            prediction_length=prediction_length,
            **self._get_predict_kwargs(),
        )[0]

        quantiles = self.model_pipeline.quantiles
        order = np.argsort(quantiles, kind="stable")
        quantiles = [quantiles[i] for i in order]
        # (n_variates, n_quantiles, len(fh)), sorted along quantile axis
        values = pred_tensor[:, :, step_indices].detach().float().cpu().numpy()
        values = np.sort(values[:, order, :], axis=1)

        return values, quantiles, pred_index

    def _predict(self, fh, X=None):
        """Forecast time series at future horizon.

        Parameters
        ----------
        fh : ForecastingHorizon
            Forecasting horizon.
        X : pd.DataFrame, optional
            Future exogenous covariates.

        Returns
        -------
        y_pred : pd.DataFrame
            Point forecasts (median of the native quantile grid).
        """
        values, quantiles, pred_index = self._run_forecast(fh, X)

        median_idx = quantiles.index(0.5)
        point_forecast = values[:, median_idx, :].T

        return pd.DataFrame(
            point_forecast,
            index=pred_index,
            columns=self._get_varnames(),
        )

    def _predict_quantiles(self, fh, X, alpha):
        """Compute/return prediction quantiles for a forecast.

        Parameters
        ----------
        fh : ForecastingHorizon
            Forecasting horizon.
        X : pd.DataFrame, optional
            Future exogenous covariates.
        alpha : list of float
            Quantile levels to forecast. Levels between native quantiles are
            linearly interpolated; levels outside the native grid are clamped.

        Returns
        -------
        quantiles : pd.DataFrame
            Quantile forecasts with MultiIndex columns ``(variable, alpha)``.
        """
        values, quantiles, pred_index = self._run_forecast(fh, X)

        levels = np.asarray(quantiles, dtype=float)
        # (n_variates, n_quantiles, len(fh)) -> (n_variates, len(alpha), len(fh))
        interpolated = np.apply_along_axis(
            lambda q: np.interp(alpha, levels, q), 1, values
        )
        data = interpolated.transpose(2, 0, 1).reshape(len(pred_index), -1)
        columns = pd.MultiIndex.from_product([self._get_varnames(), alpha])

        return pd.DataFrame(data, index=pred_index, columns=columns)

    def _predict_proba(self, fh, X=None, marginal=True):
        """Compute/return fully probabilistic forecasts.

        Parameters
        ----------
        fh : ForecastingHorizon
            Forecasting horizon.
        X : pd.DataFrame, optional
            Future exogenous covariates.
        marginal : bool, optional (default=True)
            Whether the returned distribution is marginal by time index.

        Returns
        -------
        pred_dist : skpro HistogramQPD
            Predictive distribution parameterized by the native quantile grid
            ``model_pipeline.quantiles``.
        """
        from skpro.distributions import HistogramQPD

        values, quantiles, pred_index = self._run_forecast(fh, X)

        columns = self._get_varnames()
        # HistogramQPD expects rows indexed by (quantile_level, time_index)
        row_index = pd.MultiIndex.from_product([quantiles, pred_index])
        data = values.transpose(1, 2, 0).reshape(
            len(quantiles) * len(pred_index), len(columns)
        )
        q_df = pd.DataFrame(data, index=row_index, columns=columns)

        return HistogramQPD(q_df, tails="mass", index=pred_index, columns=columns)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return [
            {"model_path": "amazon/chronos-3-tiny"},
            {
                "model_path": "amazon/chronos-3-tiny",
                "context_length": 64,
                "symmetric_averaging": False,
                "context_upsampling": False,
                "predict_kwargs": {"batch_size": 64},
            },
        ]


@_multiton
class _CachedChronos3:
    """Cached Chronos-3 pipeline to share one immutable instance in memory."""

    def __init__(self, key):
        self.key = key
        self.model_pipeline = None

    def load_from_checkpoint(self, load_kwargs):
        """Load Chronos-3 pipeline from pretrained checkpoint.

        ``load_kwargs`` are not stored, so that a load that failed because of a
        wrong token, which is not part of the key, can be retried with another.
        """
        if self.model_pipeline is not None:
            return self.model_pipeline

        from chronos import Chronos3Pipeline

        pipeline = Chronos3Pipeline.from_pretrained(**load_kwargs)
        pipeline.model.eval()
        self.model_pipeline = pipeline
        return self.model_pipeline
