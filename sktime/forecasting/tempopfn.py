# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

"""Implements TempoPFN forecaster."""

__all__ = ["TempoPFNForecaster"]

import numpy as np
import pandas as pd

from sktime.forecasting.base import BaseForecaster
from sktime.utils.singleton import _multiton
from sktime.utils.validation import is_int


class TempoPFNForecaster(BaseForecaster):
    """Interface to the TempoPFN zero-shot foundation model forecaster.

    TempoPFN is a univariate time series foundation model based on a linear
    RNN (Gated DeltaProduct), pretrained purely on synthetic data [1]_.
    It natively handles missing values via a learned NaN embedding and outputs
    nine quantiles from ``0.1`` to ``0.9``. Official code and Apache-2.0
    pretrained weights are hosted at [2]_ and [3]_.

    The model is zero-shot. Both ``fit`` and ``update`` keep the most recent
    ``max_context_length`` observations without retraining the model.
    Multivariate ``y`` columns are forecast independently.

    The point forecast returned by ``predict`` is the median (``0.5``
    quantile), as TempoPFN has no separate mean output. ``predict_quantiles``
    linearly interpolates requested levels on the native ``0.1, ..., 0.9``
    grid and clamps levels outside that range to the outermost native
    quantiles. ``predict_proba`` returns a ``skpro`` ``HistogramQPD`` with
    ``tails="mass"`` on the same grid, consistent with ``predict_quantiles``.

    Upstream inference uses CUDA-only ``bfloat16`` Triton kernels from
    ``flash-linear-attention``. ``sktime`` vendors a pure-PyTorch inference
    implementation in ``sktime.libs.tempopfn`` that runs on CPU or CUDA in
    ``float32``. Forecasts therefore differ slightly from upstream GPU
    ``bfloat16`` runs (within ~0.6% relative error across reference checks,
    bounded by ``bfloat16`` precision).

    Calendar features are derived from the index of ``y``. Supported native
    frequencies (``A``/``YE``, ``Q``/``QE``, ``M``/``ME``, ``W``, ``D``,
    ``h``, ``s``, ``1min``, ``5min``, ``10min``, ``15min``, ``30min``) and
    start-anchored aliases (``MS``, ``QS``, ``YS``) map directly, as do ``60min``
    (to ``h``) and ``1440min`` (to ``D``). Other minute multiples, business
    and multi-step frequencies (e.g. ``B``, ``C``, ``BMS``, ``BME``, ``2h``)
    are approximated by the nearest calendar unit with a warning. Anchored
    frequencies are mapped to weeks ending on Sunday and to calendar quarters and
    years, with a warning if the anchor differs, e.g. ``W-MON`` or ``QE-FEB``.
    Integer and ``RangeIndex`` series use a synthetic daily calendar starting on
    ``1700-01-01``. Regular datetime indices without a frequency raise a
    ``ValueError``.

    As in the upstream model, some calendar features are scaled by their maximum
    over the forecast range. The forecast for a given step can therefore change
    slightly with the largest step in ``fh``.

    Parameters
    ----------
    model_path : str or None, default="AutoML-org/TempoPFN"
        Hugging Face repository id or local directory holding ``config.json``
        and ``models/checkpoint_38M.pth`` (Apache-2.0, ungated). If ``None``,
        a tiny model with fixed random weights is initialized for testing
        without downloading weights; its forecasts are meaningless.

    device : str, default="cpu"
        PyTorch device string, e.g. ``"cpu"`` or ``"cuda"``.

    max_context_length : int, default=3072
        Maximum number of recent observations to retain. Must be a positive
        integer. Longer histories are truncated from the left.

    revision : str or None, default=None
        Hugging Face revision (branch, tag or commit) of ``model_path``. ``None``
        uses the default branch. Ignored for local directories.

    References
    ----------
    .. [1] Moroshan, V., Siems, J., Zela, A., Carstensen, T., & Hutter, F.
       (2025). TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot
       Time Series Forecasting. https://arxiv.org/abs/2510.25502
    .. [2] https://github.com/automl/TempoPFN
    .. [3] https://huggingface.co/AutoML-org/TempoPFN

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.tempopfn import TempoPFNForecaster
    >>> from sktime.split import temporal_train_test_split
    >>> y = load_airline()
    >>> y_train, y_test = temporal_train_test_split(y)
    >>> forecaster = TempoPFNForecaster()  # doctest: +SKIP
    >>> forecaster.fit(y_train)  # doctest: +SKIP
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    """

    _tags = {
        "category": ["deep_learning", "foundation_model"],
        "authors": ["vlad-moroshan", "arberzela", "hasanfaesal"],
        "maintainers": ["hasanfaesal"],
        "python_dependencies": [
            "torch>=2.1",
            "huggingface_hub",
            "einops",
            "pandas>=2.2",
        ],
        "capability:multivariate": False,
        "capability:exogenous": False,
        "capability:missing_values": True,
        "capability:pred_int": True,
        "capability:pred_int:insample": False,
        "capability:insample": False,
        "capability:update": True,
        "requires-fh-in-fit": False,
        "y_inner_mtype": "pd.DataFrame",
        "tests:vm": True,
        "tests:libs": ["sktime.libs.tempopfn"],
        "tests:specific": ["sktime.forecasting.tests.test_tempopfn"],
    }

    def __init__(
        self,
        model_path: str | None = "AutoML-org/TempoPFN",
        device: str = "cpu",
        max_context_length: int = 3072,
        revision: str | None = None,
    ):
        self.model_path = model_path
        self.device = device
        self.max_context_length = max_context_length
        self.revision = revision

        super().__init__()

    def _get_model(self):
        """Return the TempoPFN model, loading it once per process."""
        key = (self.model_path, self.device, self.revision)
        return _CachedTempoPFN(key, self.model_path, self.device, self.revision).load()

    def _slice_context(self, y):
        """Copy the latest observations without retaining the full index."""
        context = y.iloc[-int(self.max_context_length) :].copy()
        # DataFrame.copy() can still share the original index's underlying array.
        context.index = context.index.copy(deep=True)
        return context

    def _fit(self, y, X=None, fh=None):
        """Fit the forecaster to training data.

        Loads the model into the cache and stores ``y`` as context.

        Parameters
        ----------
        y : pd.DataFrame
            Target time series.
        X : pd.DataFrame, optional
            Ignored, exogenous data is not supported.
        fh : ForecastingHorizon, optional
            Forecasting horizon.

        Returns
        -------
        self
        """
        if not is_int(self.max_context_length) or self.max_context_length < 1:
            raise ValueError(
                f"`max_context_length` must be a positive integer, "
                f"got {self.max_context_length!r}."
            )
        self._get_model()
        self._context_y = self._slice_context(y)
        self._freq = getattr(self.cutoff, "freq", None)
        return self

    def _update(self, y, X=None, update_params=True):
        """Append new observations to the stored context."""
        from sktime.datatypes import update_data

        combined = update_data(self._context_y, y)
        self._context_y = self._slice_context(combined)
        # short update chunks can have no frequency, so keep the one known from fit,
        # also on the cutoff, where a new fh in predict takes its frequency from
        cutoff_freq = getattr(self.cutoff, "freq", None)
        if self._freq is None:
            self._freq = cutoff_freq
        elif cutoff_freq is None:
            self._set_cutoff(pd.DatetimeIndex(self.cutoff, freq=self._freq))
        return self

    def _run_forecast(self, fh):
        """Return sorted native quantiles at ``fh``, shape ``(len(fh), 9)``."""
        import torch

        from sktime.libs.tempopfn.constants import BASE_START_DATE
        from sktime.libs.tempopfn.containers import BatchTimeSeriesContainer
        from sktime.libs.tempopfn.frequency import Frequency

        model = self._get_model()
        y = self._context_y
        idx = y.index

        if isinstance(idx, (pd.DatetimeIndex, pd.PeriodIndex)):
            first = idx[0]
            if isinstance(idx, pd.PeriodIndex):
                first = first.to_timestamp()
            start = first.to_datetime64()
            freq = _to_tempopfn_freq(self._freq, self)
        else:
            # integer index has no calendar, so use a synthetic daily one
            start, freq = BASE_START_DATE, Frequency.D

        steps = fh.to_relative(self.cutoff).to_numpy()
        history = torch.tensor(y.to_numpy(dtype=np.float32), device=self.device)
        container = BatchTimeSeriesContainer(
            history_values=history.reshape(1, -1, 1),
            future_values=torch.zeros(1, int(steps.max()), 1, device=self.device),
            start=[start],
            frequency=[freq],
        )
        with torch.no_grad():
            out = model(container, drop_enc_allow=False)
            pred = model.scaler.inverse_scale(out["result"], out["scale_statistics"])
        # the model does not enforce non-crossing quantiles, HistogramQPD needs them
        return np.sort(pred[0, steps - 1, 0, :].cpu().numpy(), axis=1)

    def _predict(self, fh, X=None):
        """Forecast time series at future horizon.

        Parameters
        ----------
        fh : ForecastingHorizon
            Forecasting horizon.
        X : pd.DataFrame, optional
            Ignored, exogenous data is not supported.

        Returns
        -------
        y_pred : pd.DataFrame
            Median forecasts.
        """
        median_ix = self._get_model().quantiles.index(0.5)
        return pd.DataFrame(
            self._run_forecast(fh)[:, median_ix],
            index=fh.to_absolute_index(self.cutoff),
            columns=self._get_varnames(),
        )

    def _predict_quantiles(self, fh, X, alpha):
        """Compute prediction quantiles for a forecast.

        Requested levels are linearly interpolated on the native quantile grid
        ``0.1, ..., 0.9``. Levels outside that range are clamped to the nearest
        native quantile.

        Parameters
        ----------
        fh : ForecastingHorizon
            Forecasting horizon.
        X : pd.DataFrame, optional
            Ignored, exogenous data is not supported.
        alpha : list of float
            Quantile levels to compute.

        Returns
        -------
        quantiles : pd.DataFrame
            Column multi-index: variable name, then quantile level.
        """
        levels = self._get_model().quantiles
        native = self._run_forecast(fh)
        values = np.stack([np.interp(alpha, levels, row) for row in native])
        return pd.DataFrame(
            values,
            index=fh.to_absolute_index(self.cutoff),
            columns=pd.MultiIndex.from_product([self._get_varnames(), alpha]),
        )

    def _predict_proba(self, fh, X, marginal=True):
        """Compute a fully probabilistic forecast.

        Returns a ``skpro`` ``HistogramQPD`` built from the native quantile grid
        ``0.1, ..., 0.9``. ``tails="mass"`` puts the remaining tail probability as
        point masses at the outermost native quantiles, matching the clamping of
        ``predict_quantiles``.

        Parameters
        ----------
        fh : ForecastingHorizon
            Forecasting horizon.
        X : pd.DataFrame, optional
            Ignored, exogenous data is not supported.
        marginal : bool, default=True
            Ignored, the returned distribution is always marginal.

        Returns
        -------
        pred_dist : skpro.distributions.HistogramQPD
            Predictive distribution, one row per step of ``fh``.
        """
        from skpro.distributions import HistogramQPD

        levels = self._get_model().quantiles
        native = self._run_forecast(fh)
        index = fh.to_absolute_index(self.cutoff)
        columns = self._get_varnames()
        # rows of quantile_df are (quantile level, time index), see HistogramQPD docs
        quantile_df = pd.DataFrame(
            native.T.reshape(-1, 1),
            index=pd.MultiIndex.from_product([levels, index]),
            columns=columns,
        )
        return HistogramQPD(quantile_df, tails="mass", index=index, columns=columns)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return [
            {"model_path": None},
            {"model_path": None, "max_context_length": 16},
        ]


# anchors that give the same calendar as TempoPFN's W-SUN, QE-DEC and YE-DEC
_QUARTER_END = ("MAR", "JUN", "SEP", "DEC")
_MATCHING_ANCHORS = {
    "W": ("SUN",),
    "Q": _QUARTER_END,
    "QE": _QUARTER_END,
    "QS": ("JAN", "APR", "JUL", "OCT"),
    "A": ("DEC",),
    "Y": ("DEC",),
    "YE": ("DEC",),
    "YS": ("JAN",),
}


def _to_tempopfn_freq(offset, obj):
    """Map a pandas frequency offset to the closest TempoPFN ``Frequency``."""
    from sktime.libs.tempopfn.frequency import Frequency, parse_frequency
    from sktime.utils.warnings import warn

    if offset is None:
        raise ValueError(
            "TempoPFNForecaster needs a regular time index with a frequency, "
            "but the index of y has none."
        )
    freqstr = offset.freqstr
    base, _, anchor = offset.rule_code.partition("-")
    if base == "min":
        # upstream maps every minute multiple it does not know, e.g. 60min, to 1min
        minutes = {
            1: Frequency.T1,
            5: Frequency.T5,
            10: Frequency.T10,
            15: Frequency.T15,
            30: Frequency.T30,
            60: Frequency.H,
            1440: Frequency.D,
        }
        nearest = min(minutes, key=lambda n: abs(n - offset.n))
        if nearest != offset.n:
            warn(
                f"TempoPFN has no '{freqstr}' frequency, approximating it by "
                f"'{minutes[nearest].value}'.",
                obj=obj,
            )
        return minutes[nearest]
    # upstream maps multiples like 2h to h, so the calendar features would step wrongly
    if offset.n != 1:
        warn(
            f"TempoPFN has no '{freqstr}' frequency, calendar features use "
            f"'{base}' steps instead.",
            obj=obj,
        )
    if anchor and anchor not in _MATCHING_ANCHORS.get(base, (anchor,)):
        warn(
            f"TempoPFN has no '{freqstr}' frequency, calendar features ignore the "
            f"anchor '{anchor}' and use the default '{base}' calendar.",
            obj=obj,
        )
    try:
        return parse_frequency(freqstr)
    except NotImplementedError:
        pass

    # start-anchored periods are the same calendar unit as end-anchored ones
    exact = {"MS": Frequency.M, "QS": Frequency.Q, "YS": Frequency.A}
    approx = {
        "B": Frequency.D,
        "C": Frequency.D,
        "BMS": Frequency.M,
        "BME": Frequency.M,
    }
    if base in exact:
        return exact[base]
    if base in approx:
        warn(
            f"TempoPFN has no '{freqstr}' frequency, approximating it by "
            f"'{approx[base].value}'.",
            obj=obj,
        )
        return approx[base]
    raise ValueError(
        f"TempoPFNForecaster does not support frequency '{freqstr}'. Supported: "
        f"{[f.value for f in Frequency]}, plus MS, QS, YS, B, C, BMS, BME."
    )


@_multiton
class _CachedTempoPFN:
    """Multiton cache for a loaded TempoPFN model, keyed by path, device, revision."""

    def __init__(self, key, model_path, device, revision):
        self.key = key
        self.model_path = model_path
        self.device = device
        self.revision = revision
        self.model = None

    def load(self):
        """Load the model on first call and return the cached instance."""
        if self.model is None:
            from sktime.libs.tempopfn import load_tempopfn, tiny_tempopfn

            if self.model_path is None:
                self.model = tiny_tempopfn(self.device)
            else:
                self.model = load_tempopfn(self.model_path, self.device, self.revision)
        return self.model
