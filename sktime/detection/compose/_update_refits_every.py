"""Detector wrapper that refits on update."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd

from sktime.detection.base import BaseDetector

__all__ = ["UpdateRefitsEveryDetector"]


class UpdateRefitsEveryDetector(BaseDetector):
    """Refit a detector on all stored data, every ``refit_interval`` on update.

    Stores all data seen in ``fit`` and ``update``.
    If ``update`` is called and ``refit_interval`` or more has passed since the
    last refit, refits a clone of ``detector`` on all data seen so far.
    Otherwise, calls ``update`` of the fitted ``detector_`` with the new data.

    The new rows passed to ``detector_.update`` keep the index labels of the
    stored data, so they continue the labels that ``detector_`` has seen.
    If an integer index restarts and the stored labels have to be renumbered,
    ``update`` refits instead, since the labels stored in ``detector_``
    no longer match.

    Parameters
    ----------
    detector : sktime detector, i.e., estimator inheriting from BaseDetector
        the detector to be refit on update

    refit_interval : int, pd.Timedelta or np.timedelta64, optional (default=0)
        how much new data must come in after the last refit,
        before ``update`` refits ``detector`` again.
        default = 0, i.e., refits on every ``update``

        * if ``int``, the number of rows (time points) stored since the last refit,
          for any index of ``X``
        * if ``pd.Timedelta`` or ``np.timedelta64``, the time since the last refit,
          i.e., the last stored index value minus the last index value at the
          last refit. A ``np.timedelta64`` is converted to ``pd.Timedelta``.
          Only possible if the index of ``X`` seen in ``fit`` is a ``DatetimeIndex``.

        Between refits, ``update`` calls ``update`` of the fitted ``detector_``
        with the new rows only. What that does depends on ``detector``.
        A detector without its own ``_update`` uses the default ``update`` of
        ``BaseDetector``. While ``remember_data`` is on, this refits on the data
        the detector stored itself, and pools ``y`` with ``combine_first``,
        so ``y`` events can be lost (see sktime issue #11607).

    Attributes
    ----------
    detector_ : sktime detector
        clone of ``detector``, fitted to all data seen up to the last refit,
        and updated with the data seen after it
    n_rows_last_refit_ : int
        number of rows stored when ``detector_`` was last refit

    Examples
    --------
    >>> import pandas as pd
    >>> from sktime.detection.compose import UpdateRefitsEveryDetector
    >>> from sktime.detection.dummy import DummyRegularAnomalies
    >>> X = pd.DataFrame({"a": range(20)}, dtype=float)
    >>> X0 = X.iloc[:10]
    >>> X1 = X.iloc[10:]
    >>> detector = UpdateRefitsEveryDetector(DummyRegularAnomalies())
    >>> detector.fit(X0)
    UpdateRefitsEveryDetector(...)
    >>> # update refits the inner detector on X0 and X1 together
    >>> detector.update(X1)
    UpdateRefitsEveryDetector(...)
    >>> y_pred = detector.predict(X)

    Refit only after 12 or more new rows:

    >>> X = pd.DataFrame({"a": range(30)}, dtype=float)
    >>> detector = UpdateRefitsEveryDetector(DummyRegularAnomalies(), refit_interval=12)
    >>> detector.fit(X.iloc[:10])
    UpdateRefitsEveryDetector(...)
    >>> # first update, 10 < refit_interval = 12, so calls update of detector_
    >>> detector.update(X.iloc[10:20])
    UpdateRefitsEveryDetector(...)
    >>> # second update, 20 >= refit_interval = 12, so refits on all 30 rows
    >>> detector.update(X.iloc[20:30])
    UpdateRefitsEveryDetector(...)
    >>> y_pred = detector.predict(X)
    """

    _tags = {
        "authors": "yash-sangwan",
        "capability:update": True,
        "fit_is_empty": False,
        "learning_type": "unsupervised",
        # CI and test flags
        # -----------------
        "tests:core": True,  # should tests be triggered by framework changes?
    }

    def __init__(self, detector, refit_interval=0):
        self.detector = detector
        self.refit_interval = refit_interval

        super().__init__()

        tags_to_clone = [
            "learning_type",
            "task",
            "capability:multivariate",
            "capability:missing_values",
        ]
        self.clone_tags(self.detector, tags_to_clone)

        # own data store, BaseDetector writes to _X and _y itself
        self._X_pool = None
        self._y_pool = None

    def _fit(self, X, y=None):
        """Reset the store to ``X`` and ``y``, then fit a clone of ``detector``."""
        # int or pd.Timedelta, np.timedelta64 is converted to pd.Timedelta
        self._refit_interval = _check_refit_interval(self.refit_interval, X.index)

        self._X_pool = X
        self._y_pool = y

        self._refit()
        return self

    def _update(self, X, y=None):
        """Store the new data, then refit or update ``detector_``."""
        index_stored = self._X_pool.index
        n_stored = len(index_stored)
        self._X_pool = _append_X(self._X_pool, X)
        self._y_pool = _append_y(self._y_pool, y, offset=n_stored)

        # labels stored in detector_ no longer match if the stored rows were
        # renumbered, e.g., after an integer index that restarts
        renumbered = not self._X_pool.index[:n_stored].equals(index_stored)

        if renumbered or self._time_since_last_refit() >= self._refit_interval:
            self._refit()
        else:
            # pass only the new rows, with the labels of the stored data,
            # so they continue the labels that detector_ has seen
            X_new = self._X_pool.iloc[n_stored:]
            self.detector_.update(X=X_new, y=y)
        return self

    def _refit(self):
        """Fit a clone of ``detector`` on all stored data."""
        self.detector_ = self.detector.clone()
        self.detector_.fit(X=self._X_pool, y=self._y_pool)
        self.n_rows_last_refit_ = len(self._X_pool)

    def _time_since_last_refit(self):
        """Return rows, or time for a ``pd.Timedelta`` interval, since last refit."""
        n_last = self.n_rows_last_refit_
        if isinstance(self._refit_interval, pd.Timedelta):
            index = self._X_pool.index
            return index[-1] - index[n_last - 1]
        return len(self._X_pool) - n_last

    def _predict(self, X):
        """Call ``predict`` of the fitted ``detector_``."""
        return self.detector_.predict(X)

    def _predict_points(self, X):
        """Call ``predict_points`` of the fitted ``detector_``."""
        return self.detector_.predict_points(X)

    def _predict_segments(self, X):
        """Call ``predict_segments`` of the fitted ``detector_``."""
        return self.detector_.predict_segments(X)

    def _predict_scores(self, X):
        """Call ``predict_scores`` of the fitted ``detector_``."""
        return self.detector_.predict_scores(X)

    def _transform_scores(self, X):
        """Call ``transform_scores`` of the fitted ``detector_``."""
        return self.detector_.transform_scores(X)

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
        params : dict or list of dict
            Parameters to create testing instances of the class
        """
        from sktime.detection.dummy import DummyRegularAnomalies

        params0 = {"detector": DummyRegularAnomalies()}
        params1 = {"detector": DummyRegularAnomalies(step_size=3), "refit_interval": 2}

        return [params0, params1]


def _check_refit_interval(refit_interval, index):
    """Check ``refit_interval`` against ``index``, return it as int or pd.Timedelta.

    A ``np.timedelta64`` is converted to ``pd.Timedelta``.
    Raises a ``ValueError`` if ``refit_interval`` does not fit ``index``.
    """
    # np.timedelta64 is a numpy integer type, so convert it before the int check
    if isinstance(refit_interval, np.timedelta64):
        refit_interval = pd.Timedelta(refit_interval)

    if isinstance(refit_interval, bool):
        is_int = False
    else:
        is_int = isinstance(refit_interval, (int, np.integer))
    is_timedelta = isinstance(refit_interval, pd.Timedelta)

    if not is_int and not is_timedelta:
        raise ValueError(
            "UpdateRefitsEveryDetector: refit_interval must be an int, a "
            f"pd.Timedelta or a np.timedelta64, but found {refit_interval!r} "
            f"of type {type(refit_interval).__name__}."
        )
    if refit_interval < (pd.Timedelta(0) if is_timedelta else 0):
        raise ValueError(
            "UpdateRefitsEveryDetector: refit_interval must not be negative, "
            f"but found {refit_interval!r}."
        )
    if is_timedelta and not isinstance(index, pd.DatetimeIndex):
        raise ValueError(
            "UpdateRefitsEveryDetector: a pd.Timedelta or np.timedelta64 "
            "refit_interval needs X with a DatetimeIndex, but the index of X is a "
            f"{type(index).__name__}. Use an int refit_interval, "
            "the number of rows since the last refit, instead."
        )
    return refit_interval


def _append_X(X_old, X_new):
    """Append the rows of ``X_new`` after the rows of ``X_old``.

    If the index of ``X_new`` restarts, overlaps or goes back before the stored
    index, an integer index is replaced by a new ``RangeIndex``.
    Other indexes, e.g., dates, raise a ``ValueError`` in this case,
    since a new ``RangeIndex`` would not match the dates seen in ``predict``.
    """
    if X_old is None:
        return X_new
    X_all = pd.concat([X_old, X_new])
    # check both indexes, as e.g. uint64 and int64 together give a float index
    is_int = pd.api.types.is_integer_dtype
    both_int = is_int(X_old.index.dtype) and is_int(X_new.index.dtype)
    if both_int and not is_int(X_all.index.dtype):
        # uint64 labels at or above 2**63 would wrap to negative int64 numbers
        indexes = [X_old.index, X_new.index]
        if any(len(i) > 0 and int(i.max()) >= 2**63 for i in indexes):
            return X_all.reset_index(drop=True)
        X_all.index = X_old.index.astype("int64").append(X_new.index.astype("int64"))
    index = X_all.index
    if index.is_unique and index.is_monotonic_increasing:
        return X_all
    if both_int:
        return X_all.reset_index(drop=True)
    raise ValueError(
        "UpdateRefitsEveryDetector.update: the index of the new data must come "
        "after the index of the data seen so far, but some index values repeat "
        f"or go back. Last stored index value: {X_old.index[-1]!r}, "
        f"first new index value: {X_new.index[0]!r}. "
        "To start again from new data, call fit instead of update."
    )


def _append_y(y_old, y_new, offset):
    """Append the events of ``y_new`` after the events of ``y_old``.

    The ``"ilocs"`` of ``y_new`` point into the new chunk of ``X``,
    so they are shifted by ``offset``, the number of rows stored before it.
    """
    if y_new is None:
        return y_old

    y_new = y_new.copy()
    ilocs = y_new["ilocs"]
    if isinstance(ilocs.dtype, pd.IntervalDtype):
        y_new["ilocs"] = pd.arrays.IntervalArray.from_arrays(
            ilocs.array.left + offset,
            ilocs.array.right + offset,
            closed=ilocs.array.closed,
        )
    else:
        y_new["ilocs"] = ilocs + offset

    if y_old is None:
        return y_new
    return pd.concat([y_old, y_new], ignore_index=True)
