"""Exponential smoothing with linear decay for intermittent demand."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["JohnsonLiu-2035"]
__all__ = ["ESLD"]

from numbers import Real

import numpy as np
import pandas as pd

from sktime.forecasting.base import BaseForecaster


class ESLD(BaseForecaster):
    r"""Exponential Smoothing with Linear Decay for intermittent demand.

    ESLD [1]_ smooths demand size and the interval between orders separately,
    as in Croston's method. Each observed period of zero demand reduces the
    forecast by a fixed amount until it reaches zero. Demand can resume at
    any time. This makes ESLD suitable for items that may become obsolete.

    Parameters
    ----------
    alpha : float, default=0.1
        Smoothing weight in (0, 1] for the size of a new order.
    beta : float, default=0.1
        Smoothing weight in (0, 1] for the interval between orders.
        Larger values also give faster decay during periods of zero demand.

    Attributes
    ----------
    demand_ : 1D numpy.ndarray
        Smoothed size of a positive demand per item, initially zero.
    interval_ : 1D numpy.ndarray
        Smoothed number of periods between demands per item, initially zero.
    elapsed_ : 1D numpy.ndarray
        Consecutive zero demands per item since the last positive demand or
        the start of the series.

    See Also
    --------
    sktime.forecasting.croston.Croston : Holds the forecast between orders.
    sktime.forecasting.tsb.TSB : Smooths the probability of an order.

    Notes
    -----
    Supply finite, non-negative demand for consecutive periods. Each row
    represents one period. Columns model separate items independently, in
    the order seen in fit. The forecast starts at zero. The first order
    initializes the demand size :math:`Q` and the interval :math:`A` to its
    size and its one-based position. On each subsequent order of size
    :math:`y` after :math:`k` zero demands, update

    .. math::

        Q \gets \alpha y + (1-\alpha)Q, \qquad
        A \gets \beta(k+1) + (1-\beta)A.

    After :math:`k` consecutive zeros (including :math:`k=0` immediately
    after an order), equation (10) of [1]_ gives the forecast

    .. math::

        \frac{Q}{A}\max\left(0,1-\frac{\beta k}{2A}\right).

    All future steps receive this forecast until new observations arrive.
    In-sample predictions use the forecast made before observing each value.
    Historical timestamps outside the fitted observations return NaN.
    Use ``update`` with successive batches to continue the recursion.
    With time labels, only observations after each instance's own cutoff
    enter the recursion. Refit to revise past observations. NumPy batches
    supply new observations in fitted item and instance order. A 3D array
    has one shared time axis starting after the panel cutoff. Use labelled
    updates for different dates per instance. Continuing a datetime index
    with an array requires a known frequency.
    With ``update_params=False``, the cutoff advances and the batch is
    excluded from the recursion and the history of fitted forecasts.

    References
    ----------
    .. [1] Prestwich, S. D., Tarim, S. A., and Rossi, R. (2021).
       Intermittency and obsolescence: A Croston method with linear decay.
       International Journal of Forecasting, 37(2), 708-715.
       https://doi.org/10.1016/j.ijforecast.2020.08.010

    Examples
    --------
    >>> import pandas as pd
    >>> from sktime.forecasting.esld import ESLD
    >>> model = ESLD(beta=0.5).fit(pd.Series([8, 0, 0]))
    >>> model.predict(fh=[1, 4]).tolist()
    [4.0, 4.0]
    >>> _ = model.update(pd.Series([0, 0], index=[3, 4]))
    >>> model.predict(fh=[-3, -2, -1, 0, 1]).tolist()
    [8.0, 6.0, 4.0, 2.0, 0.0]
    """

    _tags = {
        "authors": ["JohnsonLiu-2035"],
        "requires-fh-in-fit": False,
        "y_inner_mtype": "pd.DataFrame",
        "capability:multivariate": True,
        "capability:exogenous": False,
        "capability:update": True,
    }

    def __init__(self, alpha=0.1, beta=0.1):
        self.alpha = alpha
        self.beta = beta
        super().__init__()

    def __post_init__(self):
        """Check the smoothing weights."""
        for name, weight in (("alpha", self.alpha), ("beta", self.beta)):
            if (
                isinstance(weight, bool)
                or not isinstance(weight, Real)
                or not 0 < weight <= 1
            ):
                raise ValueError(f"{name} must be a real number in (0, 1].")

    def _fit(self, y, X, fh):
        """Initialize the recursion and process the observations in time order."""
        self._columns = y.columns
        self.demand_ = np.zeros(y.shape[1])
        self.interval_ = np.zeros(y.shape[1])
        self.elapsed_ = np.zeros(y.shape[1], dtype=int)
        self._level = np.zeros(y.shape[1])
        self._history = {}
        return self._update(y)

    def _array_index(self, y):
        """Label positional batches before splitting a panel into series."""
        panel = y.ndim == 3
        if self._is_vectorized != panel:
            raise ValueError("Supply the same series or panel structure as in fit.")
        if not panel:
            return self._next_index(len(y))
        if self._y_schema.is_scitype != "Panel":
            raise ValueError("Fit on a panel before updating with a NumPy panel.")
        children = self.forecasters_.iloc[:, 0]
        columns = self._y_schema.X_mi_columns
        if y.shape[:2] != (len(children), len(columns)):
            raise ValueError("Supply the same instances and items as in fit.")

        return pd.MultiIndex.from_product(
            [children.index, self._next_index(y.shape[-1])],
            names=self._y_schema.X_mi_index_names,
        )

    def _next_index(self, steps):
        """Continue the current series for a positional batch."""
        last = self.cutoff[0]
        if isinstance(last, pd.Timestamp):
            freq = self.cutoff.freq
            if freq is None and self._is_vectorized:
                # Combining dated panels can drop a shared frequency.
                freqs = {child.cutoff.freq for child in self.forecasters_.iloc[:, 0]}
                if len(freqs) == 1:
                    freq = freqs.pop()
            if freq is None:
                raise ValueError("Supply dated updates for an irregular series.")
            return pd.date_range(last, periods=steps + 1, freq=freq)[1:]
        return pd.Index(last + np.arange(1, steps + 1))

    def _check_X_y(self, X=None, y=None, **kwargs):
        """Align updates before the base class advances the cutoff."""
        index = None
        if self.is_fitted and isinstance(y, np.ndarray):
            index = self._array_index(y)
        X_inner, y_inner, X_schema, y_schema = super()._check_X_y(X=X, y=y, **kwargs)
        if self.is_fitted and y_inner is not None:
            if self._is_vectorized != (y_schema is not None):
                raise ValueError("Supply the same series or panel structure as in fit.")
            if self._is_vectorized:
                # A labelled batch must not redefine positional panel order.
                y_schema = self._y_schema
            y_inner = self._new_orders(y_inner, index)

        if y_inner is not None:
            data = y_inner.to_numpy(dtype=float)
            if not np.isfinite(data).all() or (data < 0).any():
                raise ValueError("ESLD requires finite, non-negative real demand.")
        return X_inner, y_inner, X_schema, y_schema

    def _update_y_X(self, y, X=None, enforce_index_type=None):
        """Remember new rows using each instance's own endpoint."""
        previous = self.cutoff if self.is_fitted else None
        if previous is not None and self._is_vectorized:
            # The children filter their own inputs. Apply the same rule to
            # the rows stored by the parent, even for unequal histories.
            children = self.forecasters_.iloc[:, 0]
            ends = pd.Index([child.cutoff[0] for child in children])
            rows = children.index.get_indexer(y.index.droplevel(-1))
            y = y.loc[y.index.get_level_values(-1) > ends.take(rows)]
        if previous is not None and len(y) == 0:
            return
        super()._update_y_X(y, X, enforce_index_type)
        if previous is not None and self.cutoff[0] < previous[0]:
            self._set_cutoff(previous)

    def _new_orders(self, y, index):
        """Continue unlabelled batches and trim overlaps in labelled windows."""
        columns = self._y_schema.X_mi_columns if self._is_vectorized else self._columns
        if y.shape[1] != len(columns):
            raise ValueError("Supply the same number of items as in fit.")

        if index is not None:
            return pd.DataFrame(y.to_numpy(), index=index, columns=columns)

        if not y.columns.equals(columns):
            if not columns.isin(y.columns).all():
                raise ValueError("Supply the same item labels as in fit.")
            y = y.loc[:, columns]
        if self._is_vectorized:
            instances = self.forecasters_.index
            groups = y.index.droplevel(-1)
            keys = groups.unique()
            if not keys.equals(instances):
                if len(keys) != len(instances) or not keys.isin(instances).all():
                    raise ValueError("Supply the same instances as in fit.")
                order = instances.get_indexer(groups)
                y = y.iloc[np.argsort(order, kind="stable")]
            return y
        # Expanding windows in evaluate can include the entire fitted prefix.
        y = y.iloc[y.index.searchsorted(self.cutoff[0], side="right") :]
        # A short slice of an unequal panel can lose its datetime frequency.
        if (
            isinstance(y.index, pd.DatetimeIndex)
            and y.index.freq is None
            and self.cutoff.freq is not None
            and 0 < len(y) < 3
        ):
            expected = self._next_index(len(y))
            if y.index.equals(expected):
                y = y.set_axis(expected.rename(y.index.name))
        return y

    def _update(self, y, X=None, update_params=True):
        """Continue the recursion on a new batch of demand observations."""
        if not update_params:
            return self

        data = y.to_numpy(dtype=float)
        alpha, beta = float(self.alpha), float(self.beta)
        for time, orders in zip(y.index, data):
            self._history[time] = self._level
            self.elapsed_ += 1
            positive = orders > 0
            first = positive & (self.interval_ == 0)
            repeat = positive & ~first

            self.demand_[first] = orders[first]
            self.interval_[first] = self.elapsed_[first]
            self.demand_[repeat] = (
                alpha * orders[repeat] + (1 - alpha) * self.demand_[repeat]
            )
            self.interval_[repeat] = (
                beta * self.elapsed_[repeat] + (1 - beta) * self.interval_[repeat]
            )
            self.elapsed_[positive] = 0

            # Before the first order the numerator is zero.
            interval = np.maximum(1, self.interval_)
            decay = beta * self.elapsed_ / (2 * interval)
            self._level = self.demand_ / interval * np.maximum(0.0, 1 - decay)

        return self

    def _update_predict_single(self, y, fh, X=None, update_params=True):
        """Process the aligned batch once, then forecast from the new cutoff."""
        self._update(y, update_params=update_params)
        return self._predict(fh, X)

    def _predict(self, fh, X):
        """Select historical one-step forecasts and repeat the current level."""
        index = fh.to_absolute_index(self.cutoff)
        cutoff = self.cutoff[0]
        values = np.empty((len(index), len(self._columns)))
        for i, time in enumerate(index):
            values[i] = (
                self._history.get(time, np.nan) if time <= cutoff else self._level
            )
        return pd.DataFrame(values, index=index, columns=self._columns)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return test parameter settings for the estimator."""
        return [{}, {"alpha": 0.4, "beta": 0.25}]
