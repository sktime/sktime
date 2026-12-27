# !/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Implements functionality for specifying forecast horizons in sktime."""

__author__ = ["mloning", "fkiraly", "eenticott-shell", "khrapovs"]
__all__ = ["ForecastingHorizon"]

from functools import lru_cache

import numpy as np
import pandas as pd
from pandas import Timedelta
from pandas.tseries.frequencies import to_offset

from sktime.utils.datetime import _coerce_duration_to_int, _to_offset_compat
from sktime.utils.validation import (
    array_is_int,
    array_is_timedelta_or_date_offset,
    is_array,
    is_int,
    is_timedelta_or_date_offset,
)
from sktime.utils.validation.series import (
    VALID_INDEX_TYPES,
    is_in_valid_absolute_index_types,
    is_in_valid_index_types,
    is_in_valid_relative_index_types,
    is_integer_index,
)
from sktime.utils.warnings import _suppress_pd22_warning

VALID_FORECASTING_HORIZON_TYPES = int | list | np.ndarray | pd.Index

DELEGATED_METHODS = (
    "__sub__",
    "__add__",
    "__mul__",
    "__div__",
    "__divmod__",
    "__pow__",
    "__gt__",
    "__ge__",
    "__ne__",
    "__lt__",
    "__eq__",
    "__le__",
    "__radd__",
    "__rsub__",
    "__rmul__",
    "__rdiv__",
    "__rmod__",
    "__rdivmod__",
    "__rpow__",
    "__getitem__",
    "__len__",
    "max",
    "min",
)


_UNSET = object()


def _delegator(method):
    """Automatically decorate ForecastingHorizon class with pandas.Index methods.

    Also delegates method calls to wrapped pandas.Index object. methods from
    pandas.Index and delegate method calls to wrapped pandas.Index
    """

    def delegated(obj, *args, **kwargs):
        if method in ("__eq__", "__ne__") and args:
            other = args[0]
            if isinstance(other, ForecastingHorizon) and not _instances_equal(
                obj._instances, other._instances
            ):
                res = getattr(obj.to_pandas(), method)(*args, **kwargs)
                if isinstance(res, (np.ndarray, pd.Index)):
                    fill_val = method == "__ne__"
                    return np.full(res.shape, fill_val, dtype=bool)
                return method == "__ne__"
        return getattr(obj.to_pandas(), method)(*args, **kwargs)

    return delegated


def _typed_key(key):
    """Build a hashable key preserving bool/np.bool_ vs int distinction."""
    if isinstance(key, tuple):
        return tuple(
            (bool, bool(x)) if isinstance(x, (bool, np.bool_)) else (object, x)
            for x in key
        )
    if isinstance(key, (bool, np.bool_)):
        return (bool, bool(key))
    return (object, key)


def _same_key_element(a, b) -> bool:
    """Compare two index key elements without conflating bool/np.bool_ and int."""
    if isinstance(a, (bool, np.bool_)) ^ isinstance(b, (bool, np.bool_)):
        return False
    return a == b


def _same_instance_item(a, b) -> bool:
    """Compare two normalized instance items/tuples without conflating bool and int."""
    a_t = a if isinstance(a, tuple) else (a,)
    b_t = b if isinstance(b, tuple) else (b,)
    return len(a_t) == len(b_t) and all(
        _same_key_element(u, v) for u, v in zip(a_t, b_t)
    )


def _instances_equal(a, b) -> bool:
    """Compare two normalized ``_instances`` tuples (or None)."""
    if a is None and b is None:
        return True
    if a is None or b is None or len(a) != len(b):
        return False
    return all(_same_instance_item(x, y) for x, y in zip(a, b))


def _ensure_hashable_element(el):
    """Validate that an instance identifier element is non-None and hashable."""
    if el is None:
        raise TypeError(
            "Invalid `instances`. Elements must be hashable scalars (not None), "
            f"found {type(el)}."
        )
    try:
        hash(el)
    except TypeError as exc:
        raise TypeError(
            "Invalid `instances`. Elements must be hashable scalars, "
            f"found unhashable {type(el)}."
        ) from exc


def _normalize_instance_item(item):
    """Normalize one element of an `instances` specification."""
    if isinstance(item, (list, tuple, np.ndarray, pd.Index)):
        tup = tuple(item)
        if len(tup) == 0:
            raise ValueError("Invalid `instances`. Tuple/list entries cannot be empty.")
        for el in tup:
            _ensure_hashable_element(el)
        return tup
    if isinstance(item, dict):
        raise TypeError(
            "Invalid `instances`. Entries must be hashable scalars or non-empty "
            f"sequences, but found {type(item)}."
        )
    _ensure_hashable_element(item)
    return item


def _check_instances(instances):
    """Validate and normalize ``instances`` parameter for ``ForecastingHorizon``.

    Parameters
    ----------
    instances : iterable of instance IDs/tuples/lists, pd.Index, or None
        Instance identifiers or hierarchical prefixes.

    Returns
    -------
    tuple or None
        Deduplicated immutable tuple preserving first-seen order, or None.
    """
    if instances is None:
        return None
    if isinstance(instances, (str, bytes, dict)) or not hasattr(instances, "__iter__"):
        raise TypeError(
            "Invalid `instances`. Expected None, pd.Index, or an iterable of "
            f"instance keys/tuples (not str/bytes/scalar), found {type(instances)}."
        )

    if isinstance(instances, pd.MultiIndex):
        raw_items = [tuple(x) for x in instances]
    else:
        raw_items = [_normalize_instance_item(item) for item in instances]

    if len(raw_items) == 0:
        raise ValueError("Invalid `instances`. `instances` must not be empty.")

    deduped = []
    for item in raw_items:
        if any(_same_instance_item(item, existing) for existing in deduped):
            continue
        deduped.append(item)
    return tuple(deduped)


def _resolve_instances(y_inst_idx, instances):
    """Resolve ``fh.instances`` against fitted panel or hierarchical instance indices.

    Parameters
    ----------
    y_inst_idx : pd.Index, pd.MultiIndex, or None
        Unique fitted instance keys (without time level), or None for ``Series`` data.
    instances : iterable of instance IDs, tuples, or shorter hierarchical prefixes
        Requested instance selectors from ``ForecastingHorizon.instances``.

    Returns
    -------
    pd.Index or pd.MultiIndex
        Matched unique instance keys in requested order, preserving hierarchy names.
    """
    if y_inst_idx is None:
        raise ValueError(
            "`fh.instances` can only be used with Panel or Hierarchical data, "
            "not Series data."
        )

    checked_instances = _check_instances(instances)
    n_inst_levels = y_inst_idx.nlevels
    fitted_items = list(y_inst_idx)
    fitted_tuples = [
        (key, key if isinstance(key, tuple) else (key,)) for key in fitted_items
    ]

    matched_keys = []
    matched_set = set()
    for query in checked_instances:
        q_tuple = query if isinstance(query, tuple) else (query,)
        q_len = len(q_tuple)
        if q_len > n_inst_levels:
            raise ValueError(
                f"Requested instance {query!r} has {q_len} levels, which exceeds "
                f"the {n_inst_levels} instance level(s) in fitted data."
            )
        hits = [
            key
            for key, inst_t in fitted_tuples
            if all(_same_key_element(a, b) for a, b in zip(inst_t[:q_len], q_tuple))
        ]
        if not hits:
            raise ValueError(
                f"Requested instance or hierarchy prefix {query!r} was not found "
                "in fitted instances."
            )
        for key in hits:
            tkey = _typed_key(key)
            if tkey not in matched_set:
                matched_set.add(tkey)
                matched_keys.append(key)

    if n_inst_levels == 1:
        return pd.Index(matched_keys, name=y_inst_idx.name)
    return pd.MultiIndex.from_tuples(matched_keys, names=y_inst_idx.names)


def _filter_df_by_instances(
    df, matched_inst_idx, n_inst_levels=None, context="prediction index"
):
    """Filter a MultiIndex DataFrame/Series to ``matched_inst_idx`` in requested order.

    Parameters
    ----------
    df : pd.DataFrame or pd.Series with MultiIndex
        Frame whose levels ``0 .. n_inst_levels - 1`` identify instances.
    matched_inst_idx : pd.Index or pd.MultiIndex
        Ordered instance keys to retain.
    n_inst_levels : int, optional (default=None)
        Number of leading instance index levels to group by. Defaults to
        ``df.index.nlevels - 1``.
    context : str, optional (default="prediction index")
        Context label used in missing-instance error messages.

    Returns
    -------
    pd.DataFrame or pd.Series
        Filtered object containing only ``matched_inst_idx`` in requested order.
    """
    if n_inst_levels is None:
        n_inst_levels = df.index.nlevels - 1
    if n_inst_levels <= 0 or df.index.nlevels <= n_inst_levels:
        raise ValueError(
            "`fh.instances` filtering requires a Panel or Hierarchical MultiIndex."
        )
    level_arg = 0 if n_inst_levels == 1 else list(range(n_inst_levels))
    groups = {
        _typed_key(key): grp
        for key, grp in df.groupby(level=level_arg, sort=False, observed=True)
    }
    missing = [key for key in matched_inst_idx if _typed_key(key) not in groups]
    if missing:
        raise ValueError(f"Requested instance(s) {missing!r} not found in {context}.")
    return pd.concat([groups[_typed_key(key)] for key in matched_inst_idx], axis=0)


def _check_values(values) -> pd.Index:
    """Validate forecasting horizon values.

    Validation checks validity and also converts forecasting horizon values
    to supported pandas.Index types if possible.

    Parameters
    ----------
    values : int, range, list of int, array of int, certain pd.Index types
        Forecasting horizon with steps ahead to predict.

    Raises
    ------
    TypeError :
        Raised if ``values`` type is not supported

    Returns
    -------
    values : pd.Index
        Sorted and validated forecasting horizon values.
    """
    # if values are one of the supported pandas index types, we don't have
    # to do
    # anything as the forecasting horizon directly wraps the index, note that
    # isinstance() does not work here, because index types inherit from each
    # other,
    # hence we check for type equality here
    if is_in_valid_index_types(values):
        pass

    # convert single positive integer to range index 1 ... integer,
    # no further checks needed
    elif is_int(values) and values > 0:
        values = pd.Index(range(1, values + 1), dtype=int)

    # convert single non-positive integer to index with one value,
    # no further checks needed
    elif is_int(values) and values <= 0:
        values = pd.Index([values], dtype=int)

    # convert range object to pandas.RangeIndex
    # range has to be for integers, no need to separate check
    elif isinstance(values, range):
        values = pd.Index(values)

    elif is_timedelta_or_date_offset(values):
        values = pd.Index([values])

    # convert np.array or list to pandas index
    elif is_array(values) and array_is_int(values):
        values = pd.Index(values, dtype=int)

    elif is_array(values) and array_is_timedelta_or_date_offset(values):
        values = pd.Index(values)

    # otherwise, raise type error
    else:
        valid_types = (
            "int",
            "range",
            "1D np.ndarray of type int",
            "1D np.ndarray of type timedelta or dateoffset",
            "list of type int",
            *[f"pd.{index_type.__name__}" for index_type in VALID_INDEX_TYPES],
        )
        raise TypeError(
            f"Invalid `fh`. The type of the passed `fh` values is not supported. "
            f"Please use one of {valid_types}, but found type {type(values)}, "
            f"values = {values}"
        )

    # check values does not contain duplicates
    if len(values) != values.nunique():
        raise ValueError(
            "Invalid `fh`. The `fh` values must not contain any duplicates."
        )

    # return sorted values
    return values.sort_values()


def _check_freq(obj):
    """Coerce obj to a pandas frequency offset for the ForecastingHorizon.

    Parameters
    ----------
    obj : pd.Index, pd.Period, pandas offset, or None

    Returns
    -------
    pd offset

    Raises
    ------
    TypeError if the type assumption on obj is not met
    """
    if isinstance(obj, pd.offsets.BaseOffset):
        return obj
    elif hasattr(obj, "cutoff"):
        return _check_freq(obj.cutoff)
    elif isinstance(obj, (pd.Period, pd.Index)):
        return _extract_freq_from_cutoff(obj)
    elif isinstance(obj, str) or obj is None:
        return _to_offset_compat(obj)
    else:
        return None


def _extract_freq_from_cutoff(x) -> pd.offsets.BaseOffset | None:
    """Extract frequency offset from cutoff.

    Parameters
    ----------
    x : pd.Period, pd.PeriodIndex, pd.DatetimeIndex

    Returns
    -------
    pandas offset, or None if x carries no frequency information
    """
    if isinstance(x, (pd.Period, pd.PeriodIndex, pd.DatetimeIndex)):
        return x.freq
    else:
        return None


class ForecastingHorizon:
    """Forecasting horizon.

    Parameters
    ----------
    values : pd.Index, pd.TimedeltaIndex, np.array, list, pd.Timedelta, or int
        Values of forecasting horizon

        * int, positive: interpreted as forecasting horizon at period offsets
          1, 2, ..., int.
        * int, non-positive: interpreted as forecasting horizon at number of periods
          in the past or present relative to the cutoff, with a single period offset,
          the integer. At the default ``is_relative=True``,
          zero is the cutoff itself, i.e., nowcasting the last observation.
          Negative integers are interpreted as in-sample forecasting horizon values.
        * range: interpreted as forecasting horizon with values in the range
        * pd.Index of supported type: interpreted as forecasting horizon with values
          as in the index.
        * iterable of int or pd.Timedelta or date offset:
          interpreted as forecasting horizon with values in the iterable.
          Whether relative or absolute forecasting horizon is determined by the
          type of the values.

    is_relative : bool, optional (default=None)

        - If True, a relative ForecastingHorizon is created:
          values are relative to end of training series.
        - If False, an absolute ForecastingHorizon is created:
          values are absolute.
        - if None, the flag is determined automatically:
          relative, if values are of supported relative index type:
          integer-like, timedelta-like, or date offset-like types.
          absolute, if not relative and values of supported absolute index type:
          time index types, e.g., DatetimeIndex or PeriodIndex.

    freq : str, pd.Index, pandas offset, or sktime forecaster, optional (default=None)
        object carrying frequency information on values
        ignored unless values is without inferable freq

    instances : iterable, pd.Index, or None, optional (default=None)
        Optional instance selector(s) for Panel or Hierarchical forecasting.
        Entries may be panel instance IDs, full hierarchical index tuples/lists,
        or shorter hierarchical prefix tuples/lists matching all descendant instances.

    Examples
    --------
    >>> from sktime.forecasting.base import ForecastingHorizon
    >>> from sktime.forecasting.naive import NaiveForecaster
    >>> from sktime.datasets import load_airline
    >>> from sktime.split import temporal_train_test_split
    >>> import numpy as np
    >>> y = load_airline()
    >>> y_train, y_test = temporal_train_test_split(y, test_size=6)

        List as ForecastingHorizon

    >>> ForecastingHorizon([1, 2, 3])  # doctest: +SKIP
    >>> # ForecastingHorizon([1, 2, 3], is_relative=True)

        Numpy as ForecastingHorizon

    >>> ForecastingHorizon(np.arange(1, 7))  # doctest: +SKIP
    >>> # ForecastingHorizon([1, 2, 3, 4, 5, 6], is_relative=True)

        Absolute ForecastingHorizon with a pandas Index

    >>> ForecastingHorizon(y_test.index, is_relative=False) # doctest: +SKIP
    >>> # ForecastingHorizon(['1960-07', ..., '1960-12'], is_relative=False)

        Converting

    >>> # set cutoff (last time point of training data)
    >>> cutoff = y_train.index[-1]
    >>> cutoff
    Period('1960-06', 'M')
    >>> # to_relative
    >>> fh = ForecastingHorizon(y_test.index, is_relative=False)
    >>> fh.to_relative(cutoff=cutoff)  # doctest: +SKIP
    >>> # ForecastingHorizon([1, 2, 3, 4, 5, 6], is_relative=True)

    >>> # to_absolute
    >>> fh = ForecastingHorizon([1, 2, 3, 4, 5, 6], is_relative=True)
    >>> fh = fh.to_absolute(cutoff=cutoff) # doctest: +SKIP
    >>> # ForecastingHorizon(['1960-07', ..., '1960-12'], is_relative=False)

        Automatically casted ForecastingHorizon from list when calling predict()

    >>> forecaster = NaiveForecaster(strategy="drift")
    >>> forecaster.fit(y_train)
    NaiveForecaster(...)
    >>> y_pred = forecaster.predict(fh=3)
    >>> forecaster.fh  # doctest: +SKIP
    >>> # ForecastingHorizon([1, 2, 3], dtype='int64', is_relative=True)

        This is identical to give an object of ForecastingHorizon

    >>> y_pred = forecaster.predict(fh=ForecastingHorizon([1,2,3]))
    >>> forecaster.fh  # doctest: +SKIP
    >>> # ForecastingHorizon([1, 2, 3], dtype='int64', is_relative=True)
    """

    def __new__(cls, values=None, is_relative=None, freq=None, instances=None):
        """Create a new ForecastingHorizon object."""
        # We want the ForecastingHorizon class to be an extension of the
        # pandas index, but since subclassing pandas indices is not
        # straightforward, we wrap the index object instead. In order to
        # still support the basic methods of a pandas index, we dynamically
        # add some basic methods and delegate the method calls to the wrapped
        # index object.
        for method in DELEGATED_METHODS:
            setattr(cls, method, _delegator(method))
        return object.__new__(cls)

    def __init__(self, values=None, is_relative=None, freq=None, instances=None):
        # coercing inputs

        # values to pd.Index self._values
        values = _check_values(values)
        self._values = values

        # infer freq from values, if available
        # if not, infer from freq argument, if available
        if freq is not None:
            self.freq = freq
        elif hasattr(values, "index") and hasattr(values.index, "freq"):
            self.freq = values.index.freq
        elif hasattr(values, "freq"):
            self.freq = values.freq

        # infer self._is_relative from is_relative, and type of values
        # depending on type of values, is_relative is inferred
        # integers and timedeltas are interpreted as relative, by default, etc
        if is_relative is not None and not isinstance(is_relative, bool):
            raise TypeError("`is_relative` must be a boolean or None")
        # check types, note that isinstance() does not work here because index
        # types inherit from each other, hence we check for type equality
        error_msg = f"`values` type is not compatible with `is_relative={is_relative}`."
        if is_relative is None:
            if is_in_valid_relative_index_types(values):
                is_relative = True
            elif is_in_valid_absolute_index_types(values):
                is_relative = False
            else:
                raise TypeError(f"{type(values)} is not a supported fh index type")
        if is_relative:
            if not is_in_valid_relative_index_types(values):
                raise TypeError(error_msg)
        else:
            if not is_in_valid_absolute_index_types(values):
                raise TypeError(error_msg)
        self._is_relative = is_relative
        self._instances = _check_instances(instances)

    def _new(self, values=None, is_relative=None, freq=None, instances=_UNSET):
        """Construct new ForecastingHorizon based on current object.

        Parameters
        ----------
        values : pd.Index, pd.TimedeltaIndex, np.array, list, pd.Timedelta, or int
            Values of forecasting horizon.
        is_relative : bool, default=same as self.is_relative
            - If None, determined automatically: same as self.is_relative
            - If True, values are relative to end of training series.
            - If False, values are absolute.
        freq : str, optional (default=None)
            Frequency string
        instances : iterable, pd.Index, or None, optional (default=self.instances)
            Instance selectors to attach to the constructed ForecastingHorizon.

        Returns
        -------
        ForecastingHorizon :
            New ForecastingHorizon based on current object
        """
        if values is None:
            values = self._values
        if is_relative is None:
            is_relative = self._is_relative
        if freq is None:
            freq = getattr(self, "_freq", None)
        if instances is _UNSET:
            instances = self._instances
        return type(self)(
            values=values, is_relative=is_relative, freq=freq, instances=instances
        )

    @property
    def instances(self):
        """Normalized instance selectors for Panel/Hierarchical subset prediction."""
        return self._instances

    def copy(self):
        """Return a shallow copy of this ForecastingHorizon."""
        return self._new()

    def equals(self, other) -> bool:
        """Check whether two ForecastingHorizon instances are identical."""
        if not isinstance(other, ForecastingHorizon):
            return False
        return (
            self.is_relative == other.is_relative
            and self.to_pandas().equals(other.to_pandas())
            and _instances_equal(self._instances, other._instances)
        )

    @property
    def is_relative(self) -> bool:
        """Whether forecasting horizon is relative to the end of the training series.

        Returns
        -------
        is_relative : bool
        """
        return self._is_relative

    @property
    def freq(self) -> str:
        """Frequency attribute.

        Returns
        -------
        freq : pandas frequency string
        """
        if hasattr(self, "_freq") and hasattr(self._freq, "freqstr"):
            # _freq is a pandas offset, frequency string is obtained via freqstr
            return self._freq.freqstr
        elif hasattr(self, "_freq") and isinstance(self._freq, str):
            # _freq is a string, frequency string is obtained directly
            return self._freq
        else:
            return None

    @freq.setter
    def freq(self, obj) -> None:
        """Frequency setter.

        Attempts to set/update frequency from obj.
        Sets self._freq to a pandas offset object (frequency representation).
        Frequency is extracted from obj, via _check_freq.
        Raises error if _freq is already set, and discrepant from frequency of obj.

        Parameters
        ----------
        obj : str, pd.Index, BaseForecaster, pandas offset
            object carrying frequency information on self.values

        Raises
        ------
        ValueError : if freq is already set and discrepant from frequency of obj
        """
        freq_from_obj = _check_freq(obj)
        if hasattr(self, "_freq"):
            freq_from_self = self._freq
        else:
            freq_from_self = None

        if freq_from_self is not None and freq_from_obj is not None:
            with _suppress_pd22_warning():
                freqs_unequal = freq_from_self != freq_from_obj
            if freqs_unequal:
                raise ValueError(
                    "Frequencies from two sources do not coincide: "
                    f"Current: {freq_from_self}, from update: {freq_from_obj}."
                )
        elif freq_from_obj is not None:  # only freq_from_obj is not None
            self._freq = freq_from_obj
        else:
            # leave self._freq as freq_from_self, or set to None if does not exist yet
            self._freq = freq_from_self

    def to_pandas(self) -> pd.Index:
        """Return forecasting horizon's underlying values as pd.Index.

        Returns
        -------
        fh : pd.Index
            pandas Index containing forecasting horizon's underlying values.
        """
        return self._values

    def to_numpy(self, **kwargs) -> np.ndarray:
        """Return forecasting horizon's underlying values as np.array.

        Parameters
        ----------
        **kwargs : dict of kwargs
            kwargs passed to ``to_numpy()`` of wrapped pandas index.

        Returns
        -------
        fh : np.ndarray
            NumPy array containing forecasting horizon's underlying values.
        """
        return self.to_pandas().to_numpy(**kwargs)

    def _coerce_cutoff_to_index(self, cutoff):
        """Coerces cutoff to pandas index, and updates self.freq with cutoff."""
        self.freq = cutoff
        if not isinstance(cutoff, pd.Index):
            cutoff = pd.Index([cutoff])
        return cutoff

    def to_relative(self, cutoff=None):
        """Return forecasting horizon values relative to a cutoff.

        Parameters
        ----------
        cutoff : pd.Period, pd.Timestamp, int, or pd.Index, optional (default=None)
            Cutoff value required to convert a relative forecasting
            horizon to an absolute one (and vice versa).
            If pd.Index, last/latest value is considered the cutoff

        Returns
        -------
        fh : ForecastingHorizon
            Relative representation of forecasting horizon.
        """
        cutoff = self._coerce_cutoff_to_index(cutoff)
        return _to_relative(fh=self, cutoff=_HashIndex(cutoff))

    def to_absolute(self, cutoff):
        """Return absolute version of forecasting horizon values.

        Parameters
        ----------
        cutoff : pd.Period, pd.Timestamp, int, or pd.Index
            Cutoff value is required to convert a relative forecasting
            horizon to an absolute one (and vice versa).
            If pd.Index, last/latest value is considered the cutoff

        Returns
        -------
        fh : ForecastingHorizon
            Absolute representation of forecasting horizon.
        """
        cutoff = self._coerce_cutoff_to_index(cutoff)
        return _to_absolute(fh=self, cutoff=_HashIndex(cutoff))

    def to_absolute_index(self, cutoff=None):
        """Return absolute values of the horizon as a pandas.Index.

        For a forecaster ``f`` that has ``fh`` being ``self``,
        the return of this method with ``cutoff=f.cutoff`` is the same
        as the expected index of the return of the forecaster's predict methods,
        e.g., ``f.predict`` or ``f.predict_interval``

        Parameters
        ----------
        cutoff : pd.Period, pd.Timestamp, int, or pd.Index
            Cutoff value is required to convert a relative forecasting
            horizon to an absolute one (and vice versa).
            If pd.Index, last/latest value is considered the cutoff

        Returns
        -------
        fh_abs : pandas.Index
            Absolute representation of forecasting horizon.
        """
        cutoff = self._coerce_cutoff_to_index(cutoff)
        fh_abs = _to_absolute(fh=self, cutoff=_HashIndex(cutoff))
        return fh_abs.to_pandas()

    def to_absolute_int(self, start, cutoff=None):
        """Return absolute values as zero-based integer index starting from ``start``.

        Parameters
        ----------
        start : pd.Period, pd.Timestamp, int
            Start value returned as zero.
        cutoff : pd.Period, pd.Timestamp, int, or pd.Index, optional (default=None)
            Cutoff value required to convert a relative forecasting
            horizon to an absolute one (and vice versa).
            If pd.Index, last/latest value is considered the cutoff

        Returns
        -------
        fh : ForecastingHorizon
            Absolute representation of forecasting horizon as zero-based
            integer index.
        """
        cutoff = self._coerce_cutoff_to_index(cutoff)
        freq = self._freq

        absolute = self.to_absolute_index(cutoff)

        if isinstance(absolute, pd.DatetimeIndex):
            # coerce to pd.Period for reliable arithmetic and computations of
            # time deltas
            absolute = _coerce_to_period(absolute, freq=freq)

        # We here check the start value, the cutoff value is checked when we use it
        # to convert the horizon to the absolute representation below
        if isinstance(start, pd.Timestamp):
            start = _coerce_to_period(start, freq=freq)
        _check_cutoff(start, absolute)

        # Note: We should here also coerce to periods for more reliable arithmetic
        # operations as in `to_relative` but currently doesn't work with
        # `update_predict` and incomplete time indices where the `freq` information
        # is lost, see comment on issue #534
        # The following line circumvents the bug in pandas
        # periods = pd.period_range(start="2021-01-01", periods=3, freq="2H")
        # periods - periods[0]
        # Out: Index([<0 * Hours>, <4 * Hours>, <8 * Hours>], dtype = 'object')
        # [v - periods[0] for v in periods]
        # Out: Index([<0 * Hours>, <2 * Hours>, <4 * Hours>], dtype='object')
        integers = pd.Index([date - start for date in absolute])

        if isinstance(absolute, (pd.PeriodIndex, pd.DatetimeIndex)):
            integers = _coerce_duration_to_int(integers, freq=freq)

        return self._new(integers, is_relative=False)

    def to_in_sample(self, cutoff=None):
        """Return in-sample index values of fh.

        Parameters
        ----------
        cutoff : pd.Period, pd.Timestamp, int, optional (default=None)
            Cutoff value required to convert a relative forecasting
            horizon to an absolute one (and vice versa).

        Returns
        -------
        fh : ForecastingHorizon
            In-sample values of forecasting horizon.
        """
        is_in_sample = self._is_in_sample(cutoff)
        in_sample = self.to_pandas()[is_in_sample]
        return self._new(in_sample)

    def to_out_of_sample(self, cutoff=None):
        """Return out-of-sample values of fh.

        Parameters
        ----------
        cutoff : pd.Period, pd.Timestamp, int, optional (default=None)
            Cutoff value is required to convert a relative forecasting
            horizon to an absolute one (and vice versa).

        Returns
        -------
        fh : ForecastingHorizon
            Out-of-sample values of forecasting horizon.
        """
        is_out_of_sample = self._is_out_of_sample(cutoff)
        out_of_sample = self.to_pandas()[is_out_of_sample]
        return self._new(out_of_sample)

    def _is_in_sample(self, cutoff=None) -> np.ndarray:
        """Get index location of in-sample values."""
        relative = self.to_relative(cutoff).to_pandas()
        null = 0 if is_integer_index(relative) else pd.Timedelta(0)
        return relative <= null

    def is_all_in_sample(self, cutoff=None) -> bool:
        """Whether the forecasting horizon is purely in-sample for given cutoff.

        Parameters
        ----------
        cutoff : pd.Period, pd.Timestamp, int, default=None
            Cutoff value used to check if forecasting horizon is purely in-sample.

        Returns
        -------
        ret : bool
            True if the forecasting horizon is purely in-sample for given cutoff.
        """
        return sum(self._is_in_sample(cutoff)) == len(self)

    def _is_out_of_sample(self, cutoff=None) -> np.ndarray:
        """Get index location of out-of-sample values."""
        return np.logical_not(self._is_in_sample(cutoff))

    def is_all_out_of_sample(self, cutoff=None) -> bool:
        """Whether the forecasting horizon is purely out-of-sample for given cutoff.

        Parameters
        ----------
        cutoff : pd.Period, pd.Timestamp, int, optional (default=None)
            Cutoff value used to check if forecasting horizon is purely
            out-of-sample.

        Returns
        -------
        ret : bool
            True if the forecasting horizon is purely out-of-sample for given
            cutoff.
        """
        return sum(self._is_out_of_sample(cutoff)) == len(self)

    def to_indexer(self, cutoff=None, from_cutoff=True):
        """Return zero-based indexer values for easy indexing into arrays.

        Parameters
        ----------
        cutoff : pd.Period, pd.Timestamp, int, optional (default=None)
            Cutoff value required to convert a relative forecasting
            horizon to an absolute one and vice versa.
        from_cutoff : bool, optional (default=True)
            - If True, zero-based relative to cutoff.
            - If False, zero-based relative to first value in forecasting
            horizon.

        Returns
        -------
        fh : pd.Index
            Indexer.
        """
        if from_cutoff:
            relative_index = self.to_relative(cutoff).to_pandas()
            if is_integer_index(relative_index):
                return relative_index - 1
            else:
                # What does indexer mean if fh is timedelta?
                msg = (
                    "The indexer for timedelta-like forecasting horizon "
                    "is not yet implemented"
                )
                raise NotImplementedError(msg)
        else:
            relative = self.to_relative(cutoff)
            return relative - relative.to_pandas()[0]

    def _is_contiguous(self) -> bool:
        """Check if a forecasting horizon is contiguous.

        A contiguous forecasting horizon has no gaps - all time points
        between the minimum and maximum are present.

        The method handles four types of forecasting horizons:

        1. **Integer index** (relative or absolute): Checks if all integers
        between min and max are present.
        2. **PeriodIndex** (absolute only): Converts periods to integer ordinals
        and checks contiguity. Always checkable due to built-in frequency.
        3. **DatetimeIndex** (absolute only): Requires frequency information
        to determine contiguity. Returns False if frequency is unavailable.
        4. **TimedeltaIndex** (relative only): Infers the step size from the
        minimum difference between consecutive values and checks if all
        intermediate steps are present.

        Returns
        -------
        bool
            True if fh values form a contiguous sequence, False otherwise.
            Returns False for DatetimeIndex when frequency information is
            not available.
        """
        values = self.to_pandas()

        # Edge case: empty or single element is always contiguous
        if len(values) <= 1:
            return True

        # Case 1: Integer index (relative or absolute)
        if is_integer_index(values):
            sorted_vals = np.sort(values.to_numpy())
            expected_len = sorted_vals[-1] - sorted_vals[0] + 1
            return len(values) == expected_len

        # Case 2: TimedeltaIndex (relative only)
        if isinstance(values, pd.TimedeltaIndex):
            sorted_vals = values.sort_values()
            diffs = sorted_vals[1:] - sorted_vals[:-1]
            min_diff = diffs.min()
            # Check if all timedeltas are present with min_diff spacing
            expected_steps = (sorted_vals[-1] - sorted_vals[0]) / min_diff
            return len(values) == (expected_steps + 1)

        # Case 3: PeriodIndex (absolute only)
        if isinstance(values, pd.PeriodIndex):
            int_values = values.astype("int64")
            sorted_vals = np.sort(int_values)
            expected_len = sorted_vals[-1] - sorted_vals[0] + 1
            return len(values) == expected_len

        # Case 4: DatetimeIndex (absolute only)
        if isinstance(values, pd.DatetimeIndex):
            sorted_vals = values.sort_values()
            # Try to get freq from self first, then from values
            freq = self._freq if hasattr(self, "_freq") else None
            if freq is None and hasattr(values, "freq"):
                freq = values.freq

            if freq is not None:
                expected = pd.date_range(
                    start=sorted_vals[0], end=sorted_vals[-1], freq=freq
                )
                return len(values) == len(expected)
            else:
                # unknown how to determine, treat as non-contiguous for safety
                return False

        return False

    def get_expected_pred_idx(self, y=None, cutoff=None, sort_by_time=False):
        """Construct DataFrame Index expected in y_pred, return of _predict.

        Parameters
        ----------
        y : pd.DataFrame, pd.Series, pd.Index, or None
            data to compute fh relative to,
            assumed in sktime pandas based mtype or index thereof
            if None, assumes no MultiIndex
        cutoff : pd.Period, pd.Timestamp, int, or pd.Index, optional (default=None)
            Cutoff value to use in computing resulting index.
            If cutoff is not provided, is computed from ``y`` via ``get_cutoff``.
        sort_by_time : bool, optional (default=False)
            for MultiIndex returns, whether to sort by time index (level -1)

            - If True, result Index is sorted by time index (level -1)
            - If False, result Index is sorted overall

        Returns
        -------
        fh_idx : pd.Index, expected index of y_pred returned by predict
            assumes pandas based return mtype
        """
        from sktime.datatypes import get_cutoff

        def _make_y_pred(y_single):
            """Make y_pred from single instance y, used in list comprehension."""
            cutoff = get_cutoff(y_single)
            return pd.Index(self.to_absolute_index(cutoff))

        if hasattr(y, "index"):
            y_index = y.index
        elif isinstance(y, pd.Index):
            y_index = y
            y = pd.DataFrame(index=y_index)
        elif cutoff is None:
            y_index = pd.Index(y)
            y = pd.DataFrame(index=y_index)
        else:
            y_index = None

        if self._instances is not None and not isinstance(y_index, pd.MultiIndex):
            _resolve_instances(None, self._instances)

        if cutoff is None and not isinstance(y_index, pd.MultiIndex):
            _cutoff = get_cutoff(y)
        else:
            _cutoff = cutoff

        if cutoff is not None or not isinstance(y_index, pd.MultiIndex):
            fh_idx = pd.Index(self.to_absolute_index(_cutoff))

        if cutoff is not None and isinstance(y_index, pd.MultiIndex):
            y_inst_idx = y_index.droplevel(-1).unique()
            if self._instances is not None:
                y_inst_idx = _resolve_instances(y_inst_idx, self._instances)
            else:
                y_inst_idx = y_inst_idx.sort_values()
            if isinstance(y_inst_idx, pd.MultiIndex) and sort_by_time:
                fh_list = [x + (y,) for y in fh_idx for x in y_inst_idx]
            elif isinstance(y_inst_idx, pd.MultiIndex) and not sort_by_time:
                fh_list = [x + (y,) for x in y_inst_idx for y in fh_idx]
            elif sort_by_time:  # and not isinstance(y_inst_idx, pd.MultiIndex):
                fh_list = [(x, y) for y in fh_idx for x in y_inst_idx]
            else:  # not sort_by_time and not isinstance(y_inst_idx, pd.MultiIndex):
                fh_list = [(x, y) for x in y_inst_idx for y in fh_idx]

            fh_idx = pd.Index(fh_list)

        elif isinstance(y_index, pd.MultiIndex):
            y_inst_idx = y_index.droplevel(-1).unique()
            if self._instances is not None:
                y_inst_idx = _resolve_instances(y_inst_idx, self._instances)

            if isinstance(y_inst_idx, pd.MultiIndex):
                fh_list = [x + (z,) for x in y_inst_idx for z in _make_y_pred(y.loc[x])]
            else:
                fh_list = [(x, z) for x in y_inst_idx for z in _make_y_pred(y.loc[x])]

            fh_idx = pd.Index(fh_list)

            if sort_by_time:
                fh_df = pd.DataFrame(index=fh_idx)
                fh_idx = fh_df.sort_index(level=-1).index

        # replicating index names
        if hasattr(y_index, "names") and y_index.names is not None:
            fh_idx.names = y_index.names

        return fh_idx

    def __repr__(self):
        """Generate repr based on wrapped index repr."""
        class_name = self.__class__.__name__
        pandas_repr = repr(self.to_pandas()).split("(")[-1].strip(")")
        if self._instances is not None:
            return (
                f"{class_name}({pandas_repr}, is_relative={self.is_relative}, "
                f"instances={self._instances!r})"
            )
        return f"{class_name}({pandas_repr}, is_relative={self.is_relative})"


class _HashIndex:
    """Helper to make cutoff: pd.Index hashable via lru_cache."""

    def __init__(self, index):
        self.index = index

    def __hash__(self):
        return int(pd.util.hash_pandas_object(self.index).sum())


# This function needs to be outside ForecastingHorizon
# since the lru_cache decorator has known, problematic interactions
# with object methods, see B019 error of flake8-bugbear for a detail explanation.
# See more here: https://github.com/sktime/sktime/issues/2338
# We cache the results from `to_relative()` and `to_absolute()` calls to speed up
# computations, as these are the basic methods and often required internally when
# calling different methods.
@lru_cache(typed=True)
def _to_relative(fh: ForecastingHorizon, cutoff=None) -> ForecastingHorizon:
    """Return forecasting horizon values relative to a cutoff.

    Parameters
    ----------
    fh : ForecastingHorizon
    cutoff : _HashIndex wrapping pd.Index, optional (default=None)
        Cutoff value required to convert a relative forecasting
        horizon to an absolute one (and vice versa).

    Returns
    -------
    fh : ForecastingHorizon
        Relative representation of forecasting horizon.
    """
    if fh.is_relative:
        return fh._new()

    else:
        cutoff = cutoff.index  # unwrap cutoff from _HashIndex
        absolute = fh.to_pandas()
        _check_cutoff(cutoff, absolute)

        if isinstance(absolute, pd.DatetimeIndex):
            # coerce to pd.Period for reliable arithmetic and computations of
            # time deltas
            absolute = _coerce_to_period(absolute, freq=fh._freq)
            cutoff = _coerce_to_period(cutoff, freq=fh._freq)

        relative = absolute - cutoff

        # Coerce durations (time deltas) into integer values for given frequency
        if isinstance(absolute, (pd.PeriodIndex, pd.DatetimeIndex)):
            relative = _coerce_duration_to_int(relative, freq=fh.freq)

        return fh._new(relative, is_relative=True, freq=fh.freq)


# This function needs to be outside ForecastingHorizon
# since the lru_cache decorator has known, problematic interactions
# with object methods, see B019 error of flake8-bugbear for a detail explanation.
# See more here: https://github.com/sktime/sktime/issues/2338
@lru_cache(typed=True)
def _to_absolute(fh: ForecastingHorizon, cutoff) -> ForecastingHorizon:
    """Return absolute version of forecasting horizon values.

    Parameters
    ----------
    fh : ForecastingHorizon
    cutoff : _HashIndex wrapping pd.Index
        Cutoff value is required to convert a relative forecasting
        horizon to an absolute one (and vice versa).

    Returns
    -------
    fh : ForecastingHorizon
        Absolute representation of forecasting horizon.
    """
    if not fh.is_relative:
        return fh._new()

    else:
        cutoff = cutoff.index
        relative = fh.to_pandas()
        _check_cutoff(cutoff, relative)

        # remember timezone to restore it later
        if hasattr(cutoff, "tz"):
            old_tz = cutoff.tz
        else:
            old_tz = None

        def _to_offset(r):
            if isinstance(r, Timedelta):
                return r
            else:
                return r * to_offset(fh.freq)

        is_timestamp = isinstance(cutoff, pd.DatetimeIndex)
        # is_timelike = isinstance(cutoff, (pd.PeriodIndex, pd.DatetimeIndex))

        if is_timestamp:
            # coerce back to DatetimeIndex after operation
            # preserve the format of DatetimeIndex, see #5186
            absolute = [cutoff[0] + _to_offset(r) for r in relative]
            # this try-except block is a workaround for what seems like a bug in pandas
            # when trying to convert a PeriodIndex to a DatetimeIndex with a frequency
            # of type month-begin, which should be supported, a ValueError is raised
            # see issue #6752 for details
            try:
                absolute = pd.DatetimeIndex(absolute, freq=fh.freq)
            except ValueError as e:  # freq can not be set if missing values exist
                if "not conform" in str(e):
                    absolute = pd.DatetimeIndex(absolute)
                else:
                    raise e
        else:
            if isinstance(cutoff, pd.Index):
                cutoff = cutoff[[0] * len(relative)]
            absolute = cutoff + relative

        if old_tz is not None:
            absolute = absolute.tz_convert(old_tz)

        return fh._new(absolute, is_relative=False, freq=fh.freq)


def _check_cutoff(cutoff, index):
    """Check if the cutoff is valid based on time index of forecasting horizon.

    Validates that the cutoff is
    compatible with the time index of the forecasting horizon.

    Parameters
    ----------
    cutoff : pd.Period, pd.Timestamp, int, optional (default=None)
        Cutoff value is required to convert a relative forecasting
        horizon to an absolute one and vice versa.
    index : pd.PeriodIndex or pd.DataTimeIndex
        Forecasting horizon time index that the cutoff value will be checked
        against.
    """
    if cutoff is None:
        raise ValueError("`cutoff` must be given, but found none.")
    if isinstance(index, pd.PeriodIndex):
        assert isinstance(cutoff, (pd.Period, pd.PeriodIndex))
        assert index.freqstr == cutoff.freqstr

    if isinstance(index, pd.DatetimeIndex):
        assert isinstance(cutoff, (pd.Timestamp, pd.DatetimeIndex))


def _coerce_to_period(x, freq=None):
    """Coerce pandas time index to a alternative pandas time index.

    This coerces pd.Timestamp to pd.Period or pd.DatetimeIndex to
    pd.PeriodIndex, because pd.Period and pd.PeriodIndex allow more reliable
    arithmetic operations with time indices.

    Parameters
    ----------
    x : pandas Index or index element
        pandas Index to convert.
    freq : pandas frequency string

    Returns
    -------
    index : pd.Period or pd.PeriodIndex
        Index or index element coerced to period based format.
    """
    if isinstance(x, pd.Timestamp) and freq is None:
        freq = x.freq
        raise ValueError(
            "_coerce_to_period requires freq argument to be passed if x is pd.Timestamp"
        )
    # periods have no start/end variant, and pandas 3 no longer accepts a
    # MonthBegin offset in to_period - use the equivalent period alias instead
    if isinstance(freq, pd.offsets.MonthBegin):
        freq = f"{freq.n}M"
    elif isinstance(freq, pd.offsets.QuarterBegin):
        freq = f"{freq.n}Q"
    elif isinstance(freq, pd.offsets.YearBegin):
        freq = f"{freq.n}Y"
    return x.to_period(freq)


def _index_range(relative, cutoff):
    """Return Index Range relative to cutoff."""
    _check_cutoff(cutoff, relative)
    is_timestamp = isinstance(cutoff, pd.DatetimeIndex)

    if is_timestamp:
        # coerce to pd.Period for reliable arithmetic operations and
        # computations of time deltas
        cutoff = cutoff.to_period(cutoff.freqstr)

    if isinstance(cutoff, pd.Index):
        cutoff = cutoff[[0] * len(relative)]

    absolute = cutoff + relative

    if is_timestamp:
        # coerce back to DatetimeIndex after operation
        absolute = absolute.to_timestamp(cutoff.freqstr)
    return absolute
