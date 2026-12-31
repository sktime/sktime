# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

"""Implements T0 forecaster from The Forecasting Company."""

# This product includes software developed at The Forecasting Company.
# Copyright 2026 The Forecasting Company, Inc.

__all__ = ["T0Forecaster"]

import inspect
from contextlib import nullcontext

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state

from sktime.datatypes import update_data
from sktime.forecasting.base import BaseForecaster, ForecastingHorizon
from sktime.utils.singleton import _multiton

# minimal architecture used when model_path is None: a small, randomly-initialized
# T0 model built locally (no checkpoint download), for testing / offline use
_RANDOM_MODEL_CONFIG = {
    "embed_dim": 32,
    "num_layers": 1,
    "num_heads": 2,
    "mlp_hidden_dim": 64,
    "patch_size": 8,
    "group_every_n": 1,
    "dropout": 0.0,
    "quantile_levels": [0.1, 0.25, 0.5, 0.75, 0.9],
}


class T0Forecaster(BaseForecaster):
    """Interface to the T0 zero-shot forecaster by The Forecasting Company.

    T0 is a pretrained time series foundation model for zero-shot forecasting,
    released by The Forecasting Company [1]_, [2]_. The model is loaded from a
    pretrained checkpoint and applied without task-specific training: the context
    is stored in ``fit`` and forecasts are produced zero-shot in ``predict``.

    T0 natively supports known-future covariates (exogenous data), passed to the
    underlying model via its ``future_covariates`` argument. These covariates must
    span the context window and the forecast horizon, so exogenous data must be
    provided both in ``fit`` (past values) and ``predict`` (future values).

    Capabilities and behaviour:

    * **Multivariate** - a multi-column ``y`` is forecast column-by-column, each as
      an independent series (``capability:multivariate=True``).
    * **Probabilistic** - T0 returns quantiles on a native grid (for ``t0-alpha``,
      ``(0.1, 0.25, 0.5, 0.75, 0.9)``). ``predict_proba`` returns a ``skpro``
      ``HistogramQPD`` (requiring ``skpro>=2.14``) with ``tails="mass"`` built on
      that native grid, so ``predict_quantiles``, ``predict_interval``,
      ``predict_var``, and ``predict_proba`` are mutually consistent
      (``capability:pred_int=True``): quantiles between native levels are
      linearly interpolated, and levels outside the grid are clamped to the
      outer native quantiles. ``predict`` returns the median (0.5 quantile).
      ``predict_quantiles``, ``predict_interval``, and ``predict_var`` do not
      require ``skpro``.
    * **Exogenous** - known-future covariates are conditioned on, but must cover
      every step ``1..max(fh)``, so a non-contiguous ``fh`` requires contiguous
      ``X`` (``capability:non_contiguous_X=False``).
    * **Missing values** - ``NaN`` entries in the context are treated as missing
      (``capability:missing_values=True``).
    * **In-sample** - not supported; ``fh`` must be strictly in the future
      (``capability:insample=False``).

    Parameters
    ----------
    model_path : str or None, default="theforecastingcompany/t0-alpha"
        Path to the T0 HuggingFace model checkpoint. The default checkpoint is a
        gated model on the HuggingFace Hub, so downloading it requires accepting
        the vendor's terms on the model page and authenticating with a
        HuggingFace token. If ``None``, a small randomly-initialized T0 model is
        built locally (from the ``tfc-t0`` model code) instead of downloading any
        checkpoint - this produces untrained (meaningless) forecasts and is
        intended only for testing or offline use.
    device : str or None, default=None
        Device for inference, e.g., "cpu", "cuda", or "mps". If None, uses "cuda"
        when a CUDA device is available, otherwise "cpu".
    context_length : int or None, default=None
        Maximum context length for inference. If None, the full context is used.
    random_state : int, RandomState instance or None, optional, default=None
        Random seed for reproducibility, sklearn-compatible. If ``None``, no
        seeding is applied and the ambient random state is used. If set,
        inference runs in a forked RNG seeded from ``random_state``, leaving the
        global RNG untouched. T0's inference is deterministic, so this does not
        change the forecast; it is accepted for interface consistency.
    license_accepted : bool, optional, default=False
        Whether the user has read and accepted the license terms of the ``tfc-t0``
        package and the T0 models, licensed by The Forecasting Company. Must be
        set to ``True`` to use ``T0Forecaster``; otherwise ``fit`` raises. To
        view the license, call ``T0Forecaster.print_license()``; the model card
        and gated-access terms are at
        https://huggingface.co/theforecastingcompany/t0-alpha.
    ignore_deps : bool, optional, default=False
        If True, dependency checks are skipped.

    Attributes
    ----------
    model_ : t0.T0Forecaster
        The underlying T0 model used for forecasting.

    References
    ----------
    .. [1] https://github.com/theforecastingcompany/tfc-t0
    .. [2] https://huggingface.co/theforecastingcompany/t0-alpha

    Examples
    --------
    Univariate point forecast (zero-shot):

    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.t0 import T0Forecaster
    >>> from sktime.split import temporal_train_test_split
    >>> y = load_airline()
    >>> y_train, y_test = temporal_train_test_split(y, test_size=12)
    >>> forecaster = T0Forecaster(license_accepted=True)  # doctest: +SKIP
    >>> forecaster.fit(y_train)  # doctest: +SKIP
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP

    Probabilistic forecast (T0 returns quantiles natively):

    >>> y_quantiles = forecaster.predict_quantiles(
    ...     fh=3, alpha=[0.1, 0.5, 0.9]
    ... )  # doctest: +SKIP
    >>> y_interval = forecaster.predict_interval(
    ...     fh=3, coverage=0.9
    ... )  # doctest: +SKIP

    Forecast with known-future exogenous data (``X`` in both fit and predict):

    >>> from sktime.datasets import load_longley
    >>> y, X = load_longley()
    >>> y_tr, y_te, X_tr, X_te = temporal_train_test_split(y, X, test_size=3)
    >>> forecaster = T0Forecaster(license_accepted=True)  # doctest: +SKIP
    >>> forecaster.fit(y_tr, X=X_tr)  # doctest: +SKIP
    >>> y_pred = forecaster.predict(fh=3, X=X_te)  # doctest: +SKIP

    Multivariate forecast on a real dataset (each column forecast independently):

    >>> from sktime.datasets import load_longley
    >>> _, y_multi = load_longley()  # 5-column economic indicators frame
    >>> y_multi_train = y_multi.iloc[:-3]
    >>> forecaster = T0Forecaster(license_accepted=True)  # doctest: +SKIP
    >>> forecaster.fit(y_multi_train)  # doctest: +SKIP
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["siddharth7113"],
        "maintainers": ["siddharth7113"],
        "python_dependencies": [
            "tfc-t0",
            "torch",
            "einops",
            "rotary-embedding-torch",
        ],
        "python_version": ">=3.11",
        # estimator type / capability tags
        # --------------------------------
        "category": ["deep_learning", "foundation_model"],
        "property:randomness": "random",
        "capability:random_state": True,
        "capability:multivariate": True,
        "y_inner_mtype": "pd.DataFrame",
        "X_inner_mtype": "pd.DataFrame",
        "capability:exogenous": True,
        "requires-fh-in-fit": False,
        "X-y-must-have-same-index": False,
        "capability:missing_values": True,
        "capability:insample": False,
        "capability:pred_int": True,
        "capability:pred_int:insample": False,
        "capability:non_contiguous_X": False,
        # CI and testing tags
        # -------------------
        "tests:vm": True,
        "tests:specific": ["sktime.forecasting.tests.test_t0"],
        # Shorthands
        # -----------
        "shorthands": {
            "t0": (
                'T0Forecaster(model_path="theforecastingcompany/t0-alpha", '
                "license_accepted=True)"
            ),
        },
    }

    def __init__(
        self,
        model_path: str | None = "theforecastingcompany/t0-alpha",
        device: str | None = None,
        context_length: int | None = None,
        random_state=None,
        license_accepted: bool = False,
        ignore_deps: bool = False,
    ):
        self.model_path = model_path
        self.device = device
        self.context_length = context_length
        self.random_state = random_state
        self.license_accepted = license_accepted
        self.ignore_deps = ignore_deps

        self.model_ = None

        super().__init__()

    def __dynamic_tags__(self):
        """Dynamic tag setter logic for setting tag values condition on parameters.

        This method should be used for setting dynamic tags only.
        """
        if self.ignore_deps:
            self.set_tags(python_dependencies=[])

    def __post_init__(self):
        """Post-init constructor logic: resolve device and random state.

        This method should be used for:

        * parameter validation
        * initialization logic beyond self.param = param
        * any soft dependency imports in the constructor
        """
        rng = check_random_state(self.random_state)
        self._random_state = (
            None
            if self.random_state is None
            else int(rng.randint(np.iinfo(np.int32).max))
        )

        if self.device is not None:
            self._device = self.device
        else:
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def __getstate__(self):
        """Return state for pickling, excluding the unpickleable model."""
        state = self.__dict__.copy()
        if hasattr(self, "model_"):
            state["model_"] = None
        return state

    def __setstate__(self, state):
        """Restore state from unpickled state dictionary."""
        self.__dict__.update(state)

    def _get_model_kwargs(self):
        """Collect arguments that uniquely identify a loaded model instance."""
        return {
            "pretrained_model_name_or_path": self.model_path,
            "device": self._device,
        }

    def _get_unique_key(self):
        """Build a cache key from the model-identifying arguments."""
        return str(sorted(self._get_model_kwargs().items()))

    def _load_model(self):
        """Load the (cached) T0 model for the current configuration."""
        return _CachedT0(
            key=self._get_unique_key(),
            t0_kwargs=self._get_model_kwargs(),
        ).load_from_checkpoint()

    def _ensure_model_loaded(self):
        """Reload the model if needed, e.g. after unpickling."""
        if not hasattr(self, "model_") or self.model_ is None:
            self.model_ = self._load_model()

    @classmethod
    def print_license(cls):
        """Print the license and notice shipped with the ``tfc-t0`` package."""
        import importlib

        dist = importlib.metadata.distribution("tfc-t0")
        for fname in ("licenses/LICENSE", "licenses/NOTICE"):
            text = dist.read_text(fname)
            if text:
                print(text)

    def _check_license(self):
        """Raise unless the user has accepted the T0 license.

        ``license_accepted`` must be ``True`` to use the forecaster.
        """
        if not self.license_accepted:
            raise ValueError(
                "Use of T0Forecaster is subject to the license terms of the "
                "`tfc-t0` package and the T0 models, licensed by The Forecasting "
                "Company. You must read and accept these terms to use the "
                "forecaster. To confirm acceptance, set the `license_accepted` "
                "parameter to True. To view the license, call "
                "`T0Forecaster.print_license()`; the model card and gated-access "
                "terms are at https://huggingface.co/theforecastingcompany/t0-alpha ."
            )

    def _fit(self, y, X, fh):
        """Fit forecaster to training data.

        private _fit containing the core logic, called from fit

        Writes to self:
            Sets fitted model attributes ending in "_".

        Parameters
        ----------
        y : sktime time series object
            guaranteed to be of an mtype in self.get_tag("y_inner_mtype")
            Time series to which to fit the forecaster.

            * if self.get_tag("capability:multivariate")==False:
              guaranteed to be univariate (e.g., single-column for DataFrame)
            * if self.get_tag("capability:multivariate")==True: no restrictions apply,
              the method should handle uni- and multivariate y appropriately

        fh : guaranteed to be ForecastingHorizon or None, optional (default=None)
            The forecasting horizon with the steps ahead to to predict.
            Required (non-optional) here if self.get_tag("requires-fh-in-fit")==True
            Otherwise, if not passed in _fit, guaranteed to be passed in _predict
        X : sktime time series object, optional (default=None)
            guaranteed to be of an mtype in self.get_tag("X_inner_mtype")
            Exogeneous time series to fit to.

        Returns
        -------
        self : reference to self
        """
        self._check_license()
        self.model_ = self._load_model()

        context = y
        if self.context_length is not None and context.shape[0] > self.context_length:
            context = context.iloc[-self.context_length :]

        # T0 expects context as (n_series, n_timesteps); each y column is a series
        self.context_ = context.values.T
        self._context_index = context.index
        self._y_index_names = y.index.names

        # store past covariates for _build_future_covariates; the base class
        # only maintains self._X when the "remember_data" config is True
        self._X_fit = X
        if (
            X is not None
            and self.context_length is not None
            and type(X.index) is type(context.index)
        ):
            self._X_fit = X.loc[context.index[0] :]
        return self

    def _predict(self, fh, X):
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
            The forecasting horizon with the steps ahead to to predict.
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
        q_values, levels, index, pred_out = self._run_forecast(fh, X)

        if 0.5 in levels:
            point_forecast = q_values[:, :, levels.index(0.5)]
        else:
            levels_arr = np.asarray(levels, dtype=float)
            point_forecast = np.apply_along_axis(
                lambda row: np.interp(0.5, levels_arr, row), 2, q_values
            )

        pred_df = pd.DataFrame(
            point_forecast.T,
            index=index,
            columns=self._get_varnames(),
        )
        pred_df.index.names = self._y_index_names

        return pred_df.loc[pred_df.index.isin(pred_out)]

    def _predict_quantiles(self, fh, X, alpha):
        """Compute/return prediction quantiles for a forecast.

        private _predict_quantiles containing the core logic,
            called from predict_quantiles and possibly predict_interval

        Requested levels are linearly interpolated onto the model's native
        quantile grid and clamped outside the grid via ``np.interp``, matching
        the ``HistogramQPD(..., tails="mass")`` returned by ``_predict_proba``
        while remaining ``skpro``-free.

        State required:
            Requires state to be "fitted".

        Accesses in self:
            Fitted model attributes ending in "_"
            self.cutoff

        Parameters
        ----------
        fh : guaranteed to be ForecastingHorizon
            The forecasting horizon with the steps ahead to to predict.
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
        q_values, levels, index, pred_out = self._run_forecast(fh, X)

        levels_arr = np.asarray(levels, dtype=float)
        interpolated = np.apply_along_axis(
            lambda row: np.interp(alpha, levels_arr, row), 2, q_values
        )

        var_names = self._get_varnames()
        columns = pd.MultiIndex.from_product([var_names, alpha])
        values = interpolated.transpose(1, 0, 2).reshape(len(index), -1)
        pred_df = pd.DataFrame(values, index=index, columns=columns)
        pred_df.index.names = self._y_index_names

        return pred_df.loc[pred_df.index.isin(pred_out)]

    def _predict_var(self, fh, X=None, cov=False):
        """Compute marginal predictive variance from the native quantile grid.

        Computes the exact variance of the mass-tailed piecewise-uniform
        distribution (matching ``HistogramQPD(..., tails="mass").var()``) using
        NumPy, so ``predict_var`` stays ``skpro``-free and consistent with
        ``predict_proba``.

        Parameters
        ----------
        fh : guaranteed to be ForecastingHorizon
            The forecasting horizon with the steps ahead to predict.
        X : sktime time series object, optional (default=None)
            guaranteed to be of an mtype in self.get_tag("X_inner_mtype")
            Exogenous time series for the forecast.
        cov : bool, optional (default=False)
            If True, warns and returns marginal variances (covariance across
            horizon steps is not supported).

        Returns
        -------
        pred_var : pd.DataFrame
            Marginal predictive variances with columns matching ``y`` and row
            index matching ``fh``.
        """
        if cov:
            from sktime.utils.warnings import warn

            warn(
                f"cov={cov} is not supported in T0Forecaster. "
                "Defaulting to cov=False instead.",
                obj=self,
            )

        q_values, levels, index, pred_out = self._run_forecast(fh, X)

        wanted = np.asarray(index.isin(pred_out), dtype=bool)
        sel_index = pd.Index(index[wanted])
        sel_index.names = self._y_index_names
        selected = q_values[:, wanted, :]  # (n_series, n_fh, n_levels)

        # Exact moments of HistogramQPD(..., tails="mass"), shifted by q[..., :1]
        # before squaring to avoid cancellation on large offsets.
        p = np.asarray(levels, dtype=float)
        q_shift = selected - selected[:, :, :1]
        q_lo = q_shift[:, :, :-1]
        q_hi = q_shift[:, :, 1:]
        bin_mass = np.diff(p)
        upper_mass = 1.0 - p[-1]

        mean_shift = (
            np.sum(bin_mass * 0.5 * (q_lo + q_hi), axis=-1)
            + upper_mass * q_shift[:, :, -1]
        )
        second_moment_shift = np.sum(
            bin_mass * (q_lo**2 + q_lo * q_hi + q_hi**2) / 3.0, axis=-1
        ) + upper_mass * (q_shift[:, :, -1] ** 2)
        variances = np.maximum(second_moment_shift - mean_shift**2, 0.0)

        return pd.DataFrame(variances.T, index=sel_index, columns=self._get_varnames())

    def _predict_proba(self, fh, X=None, marginal=True):
        """Compute/return fully probabilistic forecasts.

        private _predict_proba containing the core logic, called from predict_proba

        Returns a ``skpro`` ``HistogramQPD`` with ``tails="mass"`` built on the
        model's native quantile grid, placing any tail mass outside the outer
        native quantiles as point masses at those boundaries.

        Parameters
        ----------
        fh : guaranteed to be ForecastingHorizon
            The forecasting horizon with the steps ahead to predict.
        X : sktime time series object, optional (default=None)
            guaranteed to be of an mtype in self.get_tag("X_inner_mtype")
            Exogenous time series for the forecast.
        marginal : bool, optional (default=True)
            Whether returned distribution is marginal by time index.

        Returns
        -------
        pred_dist : skpro.distributions.HistogramQPD
            Quantile-parameterized predictive distribution over ``fh``.
        """
        from skbase.utils.dependencies import _check_soft_dependencies

        _check_soft_dependencies("skpro>=2.14", obj=self)
        from skpro.distributions import HistogramQPD

        q_values, levels, index, pred_out = self._run_forecast(fh, X)

        wanted = np.asarray(index.isin(pred_out), dtype=bool)
        sel_index = pd.Index(index[wanted])
        sel_index.names = self._y_index_names
        selected = q_values[:, wanted, :]  # (n_series, n_fh, n_levels)

        var_names = self._get_varnames()
        row_index = pd.MultiIndex.from_product([levels, sel_index])
        stacked = np.transpose(selected, (2, 1, 0)).reshape(
            len(row_index), len(var_names)
        )
        quantile_df = pd.DataFrame(stacked, index=row_index, columns=var_names)

        return HistogramQPD(
            quantile_df, tails="mass", index=sel_index, columns=var_names
        )

    def _get_native_quantile_levels(self):
        """Return the sorted native quantile levels of the loaded T0 model."""
        config = getattr(self.model_, "config", None)
        if config is not None and hasattr(config, "quantile_levels"):
            return sorted(float(q) for q in config.quantile_levels)
        head = getattr(self.model_, "head", None)
        if head is not None and hasattr(head, "quantile_levels"):
            return sorted(round(float(q), 6) for q in head.quantile_levels.tolist())
        return [0.1, 0.25, 0.5, 0.75, 0.9]

    def _run_forecast(self, fh, X):
        """Run the T0 model for ``fh`` on its native quantile grid.

        Shared by ``_predict``, ``_predict_quantiles``, and ``_predict_proba``:
        loads the model, builds the context and (optional) covariate tensors,
        and calls ``model.predict`` on the native grid so short- and
        long-horizon rollouts stay consistent across all prediction methods.

        Returns
        -------
        quantiles : np.ndarray of shape (n_series, horizon, n_levels)
            Sorted quantile predictions on ``levels``.
        levels : list of float
            Native quantile levels of the loaded T0 model.
        index : pd.Index
            The absolute time index spanning steps 1..horizon from the cutoff.
        pred_out : pd.Index
            The subset of ``index`` actually requested by ``fh``.
        """
        import torch

        self._ensure_model_loaded()
        levels = self._get_native_quantile_levels()

        horizon = int(max(fh.to_relative(self.cutoff)))

        context = torch.as_tensor(self.context_, dtype=torch.float32)
        n_series, context_len = context.shape

        predict_kwargs = {}
        future_covariates = self._build_future_covariates(
            X, n_series, context_len, horizon
        )
        if future_covariates is not None:
            predict_kwargs["future_covariates"] = future_covariates

        if self._random_state is None:
            rng_context = nullcontext()
        else:
            rng_context = torch.random.fork_rng(devices=[])

        sig = inspect.signature(self.model_.predict)
        if "quantile_levels" in sig.parameters:
            predict_kwargs["quantile_levels"] = levels
        else:
            predict_kwargs["quantiles"] = levels

        with rng_context:
            if self._random_state is not None:
                torch.manual_seed(self._random_state)
            out = self.model_.predict(context, horizon=horizon, **predict_kwargs)

        q_raw = out.quantiles
        if hasattr(q_raw, "detach"):
            q_raw = q_raw.detach().cpu().numpy()
        q_values = np.sort(np.asarray(q_raw, dtype=np.float64), axis=-1)

        index = (
            ForecastingHorizon(range(1, horizon + 1)).to_absolute(self._cutoff)._values
        )
        pred_out = fh.to_absolute(self.cutoff)._values
        return q_values, levels, index, pred_out

    def _check_update_covariates(self, X):
        """Validate that update covariates match the fitted covariate schema."""
        fit_has_covariates = getattr(self, "_X_fit", None) is not None
        if fit_has_covariates != (X is not None):
            raise ValueError(
                "Inconsistent exogenous data: fit and update must either "
                "both provide X or both omit it. T0 conditions forecasts "
                "on covariates spanning the full context window, so "
                "covariate presence must match between fit and update."
            )

        if X is not None:
            # select fitted columns so a missing column raises KeyError
            return X[self._X_fit.columns]
        return None

    def _update_y_X(self, y=None, X=None):
        """Validate update covariates before the base class advances cutoff."""
        if self.is_fitted and not self._is_vectorized and y is not None:
            self._check_update_covariates(X)
        super()._update_y_X(y=y, X=X)

    def _update(self, y, X=None, update_params=True):
        """Update forecaster with new observations, extending the context series.

        New observations are appended to the stored context (``self.context_``).
        If ``context_length`` is set, the context is truncated to the most
        recent ``context_length`` time points after appending.

        ``update_params`` has no effect: T0 is a zero-shot model and does not
        train, so there are no parameters to update. The context window is
        always refreshed with the new data.

        Parameters
        ----------
        y : sktime time series in ``y_inner_mtype`` format
            New observations to append to the context.
        X : sktime time series in ``X_inner_mtype`` format, optional
            New exogenous observations. Must be provided if and only if ``X``
            was provided in ``fit``; appended to the stored past covariates.
        update_params : bool, optional (default=True)
            Ignored; included for interface compatibility.

        Returns
        -------
        self : reference to self
        """
        X = self._check_update_covariates(X)

        new_vals = y.values.T  # shape (n_series, n_new_timesteps)
        self.context_ = np.concatenate([self.context_, new_vals], axis=1)
        self._context_index = self._context_index.append(y.index)

        if (
            self.context_length is not None
            and self.context_.shape[1] > self.context_length
        ):
            self.context_ = self.context_[:, -self.context_length :]
            self._context_index = self._context_index[-self.context_length :]

        # keep the stored past covariates aligned with the extended context
        if X is not None:
            self._X_fit = update_data(self._X_fit, X)
            if self.context_length is not None and type(self._X_fit.index) is type(
                self._context_index
            ):
                # drop rows older than the context window while keeping future rows
                self._X_fit = self._X_fit.loc[self._context_index[0] :]

        return self

    def _build_future_covariates(self, X, n_series, context_len, horizon):
        """Assemble the ``future_covariates`` tensor for the T0 predict call.

        T0 requires covariates spanning the context window and the horizon, i.e.
        shape ``(n_series, n_covariates, context_len + horizon)``. The context part
        is taken from the exogenous data seen in ``fit`` (``self._X_fit``), the
        horizon part from the exogenous data ``X`` passed to ``predict``.

        Returns ``None`` if no exogenous data is available.
        """
        if X is None:
            return None

        import torch

        if getattr(self, "_X_fit", None) is None:
            raise ValueError(
                "X was not provided in fit but is provided in predict. "
                "To use future covariates, provide past covariate values "
                "in fit as well."
            )

        context_index = self._context_index[-context_len:]
        if context_index.isin(self._X_fit.index).all():
            past = self._X_fit.loc[context_index].values
        elif type(context_index) is type(self._X_fit.index):
            missing = context_index.difference(self._X_fit.index)
            raise ValueError(
                "Covariate data X is missing timestamps required for the "
                f"context window: {list(missing)}."
            )
        else:
            past = self._X_fit.values[-context_len:]

        # match columns by name, the order may differ from fit
        future_X = X[self._X_fit.columns]
        horizon_index = (
            ForecastingHorizon(range(1, horizon + 1)).to_absolute(self.cutoff)._values
        )
        if horizon_index.isin(future_X.index).all():
            future = future_X.loc[horizon_index].values
        elif type(horizon_index) is type(future_X.index):
            missing = horizon_index.difference(future_X.index)
            raise ValueError(
                "Covariate data X is missing timestamps required for the "
                f"forecast horizon: {list(missing)}."
            )
        else:
            future = future_X.values[:horizon]

        covariates = np.concatenate([past, future], axis=0)  # (ctx+horizon, n_cov)

        # to (n_covariates, ctx+horizon), then broadcast across the series batch
        covariates = covariates.T
        covariates = np.broadcast_to(
            covariates[None, :, :],
            (n_series, covariates.shape[0], context_len + horizon),
        )
        return torch.as_tensor(covariates, dtype=torch.float32)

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
        return [
            {"model_path": None, "license_accepted": True},
            {"model_path": None, "random_state": 42, "license_accepted": True},
        ]


@_multiton
class _CachedT0:
    """Cached T0 model to ensure only one instance exists in memory.

    T0 is a zero-shot model and immutable, so sharing the same instance
    across multiple uses has no side effects.
    """

    def __init__(self, key, t0_kwargs):
        self.key = key
        self.t0_kwargs = t0_kwargs
        self.model = None

    def load_from_checkpoint(self):
        """Load the T0 model (pretrained checkpoint, or a local random model)."""
        if self.model is not None:
            return self.model

        from t0 import T0Forecaster as _T0Model

        model_path = self.t0_kwargs["pretrained_model_name_or_path"]
        device = self.t0_kwargs.get("device", "cpu")

        if model_path is None:
            self.model = _T0Model(**_RANDOM_MODEL_CONFIG).eval().to(device)
        else:
            # load weights straight onto the target device (faster than
            # load-then-.to); tfc-t0 uses HF Hub's PyTorchModelHubMixin, whose
            # kwarg is ``map_location``
            self.model = _T0Model.from_pretrained(
                model_path, map_location=device
            ).eval()
        return self.model
