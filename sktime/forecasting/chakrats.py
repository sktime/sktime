# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Interface to the ChakraTS-OS forecasting models by YHat Labs."""

__all__ = ["ChakraTSForecaster"]

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from sktime.forecasting.base import BaseForecaster, ForecastingHorizon
from sktime.utils.singleton import _multiton

_LICENSE_URL = "https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md"


class ChakraTSForecaster(BaseForecaster):
    """Interface to ChakraTS-OS, the open forecasting models by YHat Labs.

    ChakraTS-OS-10M [1]_ is a pretrained, zero-shot time series foundation model: a
    decoder over patches that reads a series together with its covariates and
    forecasts 21 quantiles (0.01 to 0.99). The model is loaded through the
    ``yhatmodels`` package [2]_: ``fit`` stores the context, ``predict`` forecasts it
    without any training.

    Capabilities and behaviour:

    * **Probabilistic** - the model forecasts 21 quantiles natively, so
      ``predict_quantiles``, ``predict_interval`` and ``predict_proba`` are
      available. ``predict`` returns the median (the 0.5 quantile). Quantiles
      between the native levels are interpolated linearly; levels outside 0.01 to
      0.99 are clamped to the outermost ones, and ``predict_proba`` puts the
      remaining probability there as point masses (``tails="mass"``).
    * **Multivariate** - the columns of a multi-column ``y`` are forecast jointly:
      the model reads them together, as several targets of one series.
    * **Exogenous** - ``X`` holds known-future covariates, numeric or categorical
      (text values are read as categories). They are needed in ``fit`` (over the
      history) and in ``predict`` (over steps ``1..max(fh)``).
    * **Missing values** - ``NaN`` in the context is read as missing.
    * **Long horizons** - forecasts beyond the model's step are rolled forward by
      ``yhatmodels``, each block continuing from the median of the one before.

    The weights are released under the ChakraTS non-commercial license [3]_
    (research, evaluation and benchmarks): set ``license_accepted=True`` to confirm
    that you have read and accept it. The code of ``yhatmodels`` is Apache-2.0.
    Built with ChakraTS-OS by YHat Labs.

    Parameters
    ----------
    model_path : str or None, default="yhatlabs/ChakraTS-OS-10M"
        Hugging Face repository id or local folder of a ChakraTS-OS checkpoint.
        If ``None``, a small randomly initialized model is built locally with
        ``ChakraTS.from_config`` instead, with no download: its forecasts are
        meaningless, and it is meant for tests and offline use.
    revision : str or None, default=None
        Hugging Face revision (branch, tag or commit) of ``model_path``. ``None``
        uses the latest.
    preset : {"pro", "fast"} or None, default=None
        Inference preset. ``"pro"`` reads the series at every patch size the
        model was trained on and averages the forecasts; ``"fast"`` reads it at
        the model's own patch size only, several times faster on long histories.
        ``None`` uses the checkpoint's default (``"pro"`` for ChakraTS-OS-10M).
    max_context : int or None, default=None
        Read at most this many of the last steps of the history. ``None`` uses the
        model's window (32,768 steps for ChakraTS-OS-10M). A smaller window, such
        as 8192, makes ``"pro"`` several times faster on CPU for long histories.
        For successive updates with no covariates or aligned numeric covariates,
        the forecaster keeps this window (at least one patch) and up to two
        older observations per target for clipping and rounding. Categorical
        covariates need the full history for encoding. Once history has been
        compacted, ``update`` raises ``ValueError`` for revisions before the
        most recent window. To revise earlier observations, call
        ``set_config(remember_data=True)`` before ``fit``. Arrays without
        time stamps are appended after the cutoff. NumPy covariates must
        have one row per updated target in each series. Use a dated
        DataFrame to supply additional future covariates. Dates must be
        on the fitted calendar, including corrections. For panel updates,
        series must first appear in fitted order in both targets and
        covariates. Rows from different series may be interleaved.
    device : str, default="cpu"
        Device for inference, e.g., ``"cpu"``, ``"cuda"`` or ``"mps"``.
    license_accepted : bool, default=False
        Whether you have read and accept the license of the ChakraTS-OS weights,
        at https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md .
        Must be ``True`` to use the forecaster; otherwise ``fit`` raises.

    Attributes
    ----------
    model_ : yhatmodels.ChakraTS
        The loaded model.

    References
    ----------
    .. [1] https://huggingface.co/yhatlabs/ChakraTS-OS-10M
    .. [2] https://github.com/yhatlabs/yhatmodels
    .. [3] https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.chakrats import ChakraTSForecaster
    >>> y = load_airline()
    >>> forecaster = ChakraTSForecaster(license_accepted=True)  # doctest: +SKIP
    >>> forecaster.fit(y)  # doctest: +SKIP
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    >>> y_int = forecaster.predict_interval(
    ...     fh=3, coverage=0.9
    ... )  # doctest: +SKIP

    With known-future covariates, in both ``fit`` and ``predict``:

    >>> from sktime.datasets import load_longley
    >>> from sktime.split import temporal_train_test_split
    >>> y, X = load_longley()
    >>> y_tr, y_te, X_tr, X_te = temporal_train_test_split(y, X, test_size=3)
    >>> forecaster = ChakraTSForecaster(license_accepted=True)  # doctest: +SKIP
    >>> forecaster.fit(y_tr, X=X_tr)  # doctest: +SKIP
    >>> y_pred = forecaster.predict(fh=3, X=X_te)  # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["shubham-forum"],
        # shubham-forum for yhatlabs/yhatmodels
        "maintainers": ["shubham-forum"],
        "python_dependencies": ["yhatmodels>=0.1.2"],
        "python_version": ">=3.10",
        # estimator type / capability tags
        # --------------------------------
        "category": ["deep_learning", "foundation_model"],
        "y_inner_mtype": "pd.DataFrame",
        "X_inner_mtype": "pd.DataFrame",
        "capability:multivariate": True,
        "capability:exogenous": True,
        "requires-fh-in-fit": False,
        "X-y-must-have-same-index": False,
        "capability:missing_values": True,
        "capability:insample": False,
        "capability:pred_int": True,
        "capability:pred_int:insample": False,
        "capability:non_contiguous_X": False,
        "capability:update": True,
        # CI and test flags
        # -----------------
        "tests:vm": True,
        "tests:specific": ["sktime.forecasting.tests.test_chakrats"],
    }

    def __init__(
        self,
        model_path="yhatlabs/ChakraTS-OS-10M",
        revision=None,
        preset=None,
        max_context=None,
        device="cpu",
        license_accepted=False,
    ):
        self.model_path = model_path
        self.revision = revision
        self.preset = preset
        self.max_context = max_context
        self.device = device
        self.license_accepted = license_accepted
        super().__init__()

    def __getstate__(self):
        """Return state for pickling, without the loaded model (reloaded lazily)."""
        state = self.__dict__.copy()
        state["model_"] = None
        return state

    def _load_model(self):
        """Return the cached model for this configuration."""
        kwargs = {
            "model_path": self.model_path,
            "revision": self.revision,
            "device": self.device,
        }
        return _CachedChakraTS(key=str(sorted(kwargs.items())), **kwargs).load()

    def _fit(self, y, X, fh):
        """Fit forecaster to training data: load the model and store the context.

        Parameters
        ----------
        y : pd.DataFrame
            Time series to forecast, one column per target.
        X : pd.DataFrame, optional (default=None)
            Known-future covariates over the history of ``y``.
        fh : ForecastingHorizon or None, optional (default=None)
            Not used in fitting.

        Returns
        -------
        self : reference to self
        """
        if not self.license_accepted:
            raise ValueError(
                "The ChakraTS-OS weights are released under the ChakraTS "
                f"non-commercial license, at {_LICENSE_URL} . Read it, and set "
                "license_accepted=True to confirm that you accept it."
            )
        self.model_ = self._load_model()
        info = self.model_.info
        window = info["max_context"]
        if self.max_context is not None:
            window = min(window, self.max_context)
        # Even a short forecast reads at least one patch at each scale.
        self._context_length = max(window, max(info["patch_sizes"]))
        self._remember_data = self.get_config()["remember_data"]
        self._window_start = None
        self._store_context(y, X)
        return self

    def _store_context(self, y, X):
        """Track the complete window separately from older clipping/rounding rows."""
        self._cur_y, self._cur_X = _compact_context(y, X, self._context_length)
        if len(self._cur_y) < len(y) or self._window_start is not None:
            self._window_start = y.index[-self._context_length]

    def _check_panel_order(self, data):
        """Check group keys before vectorization pairs the slices by position."""
        from sktime.datatypes import prepare_VectorizedDF

        schema, frame = prepare_VectorizedDF(data, is_scitype=self._y_schema.is_scitype)
        if not schema.get_iter_indices()[0].equals(self.forecasters_.index):
            raise ValueError("Update series must match the fitted series in order.")
        return schema, frame

    def _calendar_cutoff(self, index):
        """Build a cutoff on the fitted calendar without changing estimator state."""
        freq = getattr(self.cutoff, "freq", None)
        if not isinstance(index, pd.DatetimeIndex) or freq is None:
            return None
        # Sparse corrections may have no frequency or a different one. Check
        # each date, including revisions that leave the cutoff unchanged.
        if index.freq != freq:
            for date in index:
                if pd.isna(date) or not freq.is_on_offset(date):
                    raise ValueError(
                        f"Update date {date} is outside the fitted calendar ({freq})."
                    )
        if index[-1] <= self.cutoff[0]:
            return self.cutoff
        cutoff = index[-1:].copy()
        cutoff.freq = freq
        return cutoff

    def _validate_update(self, y, has_X):
        """Validate all series and return their time indices for positional X."""
        from sktime.datatypes import get_cutoff

        # Panel fits clone the parent configuration into each series forecaster.
        fitted = self.forecasters_.iat[0, 0] if self._is_vectorized else self
        if fitted._remember_data != self.get_config()["remember_data"]:
            raise ValueError("Refit after changing remember_data.")
        if self._is_vectorized:
            schema, frame = self._check_panel_order(y)
            children = self.forecasters_.iloc[:, 0]
            # The grouped indices preserve row order within interleaved series.
            parts = zip(children, schema.items(frame), strict=True)
            return [
                child._validate_update(part, has_X) for child, (_, _, part) in parts
            ]
        # A late calendar error would leave earlier series partially updated.
        index = getattr(y, "index", None)
        self._calendar_cutoff(index)
        if has_X != (self._cur_X is not None):
            raise ValueError(
                "update needs X exactly when fit had X, so the covariates stay "
                "aligned with the targets"
            )
        if (
            self._window_start is not None
            and not self._remember_data
            and get_cutoff(y, reverse_order=True) < self._window_start
        ):
            raise ValueError(
                f"Cannot revise observations before {self._window_start}. "
                "Call set_config(remember_data=True) before fit to retain "
                "the full history."
            )

        return index

    def _array_batch(self, data, *, target, index=None):
        """Append array targets or align array covariates to the target dates."""
        if self._is_vectorized:
            children = self.forecasters_.iloc[:, 0]
            if data.ndim != 3 or len(data) != len(children):
                raise ValueError("Expected one array slice per fitted series.")
            indices = [None] * len(children) if target else index
            frames = [
                child._array_batch(batch.T, target=target, index=dates)
                for child, batch, dates in zip(children, data, indices, strict=True)
            ]
            return pd.concat(
                frames, keys=children.index, names=self._y_schema.X_mi_index_names
            )
        history = self._cur_y if target else self._cur_X
        if target:
            steps = ForecastingHorizon(range(1, len(data) + 1))
            index = steps.to_absolute_index(self.cutoff)
        elif index is None or len(data) != len(index):
            raise ValueError(
                "NumPy X and y must match in length for each series. "
                "Use a dated DataFrame for additional future covariates."
            )
        return pd.DataFrame(data, index=index, columns=history.columns)

    def _check_X_y(self, X=None, y=None, y_inner_mtype=None, multivariate=None):
        """Check revisions before the base class changes metadata or cutoff."""
        array_type = None
        if y is not None and self.is_fitted:
            if isinstance(y, np.ndarray):
                array_type = "numpy3D" if y.ndim == 3 else "np.ndarray"
                y = self._array_batch(y, target=True)
            index = self._validate_update(y, X is not None)
            if isinstance(X, np.ndarray):
                X = self._array_batch(X, target=False, index=index)
            elif self._is_vectorized and X is not None:
                self._check_panel_order(X)
        result = super()._check_X_y(X, y, y_inner_mtype, multivariate)
        if array_type:
            # Predictions follow the last input's container, even after labelling.
            self._y_metadata["mtype"] = self._y_mtype_last_seen = array_type
        return result

    def _set_cutoff_from_y(self, y):
        """Use the series frequency before update_predict_single validates fh."""
        from sktime.datatypes import get_cutoff

        if self.is_fitted:
            cutoff = self._calendar_cutoff(y.index)
            if cutoff is not None:
                self._set_cutoff(cutoff)
                return
            if get_cutoff(y) <= self.cutoff[0]:
                return
            if isinstance(y.index, pd.DatetimeIndex):
                # Only infer from the combined window when fit supplied no offset.
                recent = self._cur_y.index[-self._context_length :]
                y = pd.DataFrame(index=recent.union(y.index)[-self._context_length :])
        super()._set_cutoff_from_y(y)

    def _update_predict_single(self, y, fh, X=None, update_params=True):
        """Use the already validated batch without converting and merging it twice."""
        self._update(y, X, update_params)
        return self._predict(fh, X)

    def _update(self, y, X=None, update_params=True):
        """Extend the stored context with new observations; the model is unchanged.

        Parameters
        ----------
        y : pd.DataFrame
            New observations of the targets.
        X : pd.DataFrame, optional (default=None)
            New observations of the covariates, required if ``X`` was passed to
            ``fit``, and not allowed otherwise.
        update_params : bool, optional (default=True)
            Ignored: the model is zero-shot and has nothing to update.

        Returns
        -------
        self : reference to self
        """
        from sktime.datatypes import update_data

        if self._remember_data:
            # BaseForecaster has already merged the corrections into the full data.
            y = self._y
            if X is not None:
                X = self._X
        else:
            y = update_data(self._cur_y, y)
            if X is not None:
                X = update_data(self._cur_X, X)
        self._store_context(y, X)
        return self

    def _run_forecast(self, fh, X):
        """Forecast steps ``1..max(fh)`` at the model's native quantile levels.

        Returns
        -------
        quantiles : np.ndarray of shape (n_targets, horizon, n_levels)
        index : pd.Index
            Absolute index of steps ``1..horizon`` after the cutoff.
        """
        if self.model_ is None:  # after unpickling
            self.model_ = self._load_model()
        horizon = int(max(fh.to_relative(self.cutoff)))
        index = ForecastingHorizon(range(1, horizon + 1)).to_absolute(self.cutoff)
        index = index.to_pandas()
        history = self._cur_y.to_numpy(dtype=np.float32).T  # (n_targets, T)
        known = None
        if self._cur_X is not None:
            if X is None:
                raise ValueError(
                    "X was passed to fit, so predict needs X over the forecast steps"
                )
            if not index.isin(X.index).all():
                raise ValueError(
                    f"X must cover every forecast step 1..{horizon} after the cutoff"
                )
            future = X.reindex(index)
            past = self._cur_X.reindex(self._cur_y.index)
            known = {}
            for col in past.columns:
                both = pd.concat(
                    [past[col].astype(object), future[col].astype(object)],
                    ignore_index=True,
                )
                numeric = is_numeric_dtype(past[col]) and not is_bool_dtype(past[col])
                known[col] = (
                    both.to_numpy(dtype=np.float32) if numeric else both.to_numpy()
                )
        out = self.model_.forecast(
            [history],
            horizon,
            quantiles="all",
            preset=self.preset,
            max_context=self.max_context,
            known=None if known is None else [known],
        )
        return np.asarray(out[0], dtype=np.float64).reshape(
            history.shape[0], horizon, -1
        ), index

    def _predict(self, fh, X):
        """Forecast the median at ``fh``.

        Parameters
        ----------
        fh : ForecastingHorizon
            The forecasting horizon.
        X : pd.DataFrame, optional (default=None)
            Known-future covariates over the forecast steps.

        Returns
        -------
        y_pred : pd.DataFrame
            Median forecasts, one column per target.
        """
        quantiles, index = self._run_forecast(fh, X)
        median = list(self.model_.quantile_levels).index(0.5)
        y_pred = pd.DataFrame(
            quantiles[:, :, median].T, index=index, columns=self._get_varnames()
        )
        wanted = fh.to_absolute_index(self.cutoff)
        return y_pred.loc[wanted].rename_axis(self._cur_y.index.names)

    def _predict_quantiles(self, fh, X, alpha):
        """Forecast quantiles at ``fh``, interpolated from the native levels.

        Parameters
        ----------
        fh : ForecastingHorizon
            The forecasting horizon.
        X : pd.DataFrame, optional (default=None)
            Known-future covariates over the forecast steps.
        alpha : list of float
            Quantile levels; levels outside the native 0.01 to 0.99 are clamped.

        Returns
        -------
        quantiles : pd.DataFrame
            Columns are a MultiIndex of (target name, alpha).
        """
        quantiles, index = self._run_forecast(fh, X)
        levels = np.asarray(self.model_.quantile_levels, dtype=float)
        columns = pd.MultiIndex.from_product([self._get_varnames(), alpha])
        values = [
            np.apply_along_axis(lambda q, a=a: np.interp(a, levels, q), 1, quantiles[v])
            for v in range(quantiles.shape[0])
            for a in alpha
        ]
        pred = pd.DataFrame(np.stack(values, axis=1), index=index, columns=columns)
        wanted = fh.to_absolute_index(self.cutoff)
        return pred.loc[wanted].rename_axis(self._cur_y.index.names)

    def _predict_proba(self, fh, X, marginal=True):
        """Forecast a distribution at ``fh`` from the native quantiles.

        Parameters
        ----------
        fh : ForecastingHorizon
            The forecasting horizon.
        X : pd.DataFrame, optional (default=None)
            Known-future covariates over the forecast steps.
        marginal : bool, optional (default=True)
            Only marginal distributions are available.

        Returns
        -------
        pred_dist : skpro.distributions.HistogramQPD
            Quantile-parameterized distribution with point masses at the outermost
            native quantiles (``tails="mass"``).
        """
        from skpro.distributions import HistogramQPD

        quantiles, index = self._run_forecast(fh, X)
        levels = [float(q) for q in self.model_.quantile_levels]
        index.names = self._cur_y.index.names
        wanted = index.isin(fh.to_absolute(self.cutoff).to_pandas())
        selected = quantiles[:, wanted, :]  # (n_targets, n_fh, n_levels)
        var_names = self._get_varnames()
        rows = pd.MultiIndex.from_product([levels, index[wanted]])
        stacked = np.transpose(selected, (2, 1, 0)).reshape(len(rows), len(var_names))
        return HistogramQPD(
            pd.DataFrame(stacked, index=rows, columns=var_names),
            tails="mass",
            index=index[wanted],
            columns=var_names,
        )

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.

        Returns
        -------
        params : list of dict
            Parameters to create testing instances of the class. The models are
            small and randomly initialized (``model_path=None``): no download.
        """
        return [
            {"model_path": None, "license_accepted": True},
            {
                "model_path": None,
                "preset": "fast",
                "max_context": 64,
                "license_accepted": True,
            },
        ]


def _compact_context(y, X, window):
    """Retain the model window and rows needed by ChakraTS post-processing."""
    if len(y) <= window + 2 * y.shape[1]:
        return y, X
    if X is not None:
        # Categories are encoded over all observations. X may also contain
        # future values that have no corresponding row in y yet.
        if not X.index.equals(y.index) or not all(
            is_numeric_dtype(dt) and not is_bool_dtype(dt) for dt in X.dtypes
        ):
            return y, X

    # yhatmodels checks the minimum and integrality of the entire float32
    # history before clipping and rounding forecasts. Keep a minimum and
    # one fractional observation (if present) per target outside the window.
    old = y.iloc[:-window].to_numpy(dtype=np.float32)
    old = np.where(np.isnan(old), np.inf, old)
    minima = old.argmin(axis=0)
    if X is not None and not np.isfinite(old).any():
        # When all older targets are missing, an observed covariate can
        # still distinguish a long history from leading padding.
        past = X.iloc[:-window].to_numpy(dtype=np.float32)
        minima[:] = np.isfinite(past).any(axis=1).argmax()
    fractional = old != np.round(old)
    examples = fractional.argmax(axis=0)[fractional.any(axis=0)]
    keep = np.r_[np.union1d(minima, examples), np.arange(len(old), len(y))]
    return y.iloc[keep], X.iloc[keep] if X is not None else None


@_multiton
class _CachedChakraTS:
    """Cached ChakraTS model, so a checkpoint is loaded once per configuration.

    Forecasting does not change the model, so forecasters can share it.
    """

    def __init__(self, key, model_path, revision, device):
        self.key = key
        self.model_path = model_path
        self.revision = revision
        self.device = device
        self.model = None

    def load(self):
        """Load the model (a checkpoint, or a small random one) if not yet loaded."""
        if self.model is None:
            from yhatmodels import ChakraTS

            if self.model_path is None:
                self.model = ChakraTS.from_config(seed=0, device=self.device)
            else:
                # license_accepted=True on the forecaster is the user's acceptance
                self.model = ChakraTS.from_pretrained(
                    self.model_path,
                    device=self.device,
                    revision=self.revision,
                    accept_license=True,
                )
        return self.model
