"""Lagging transformer."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["fkiraly"]

import numpy as np
import pandas as pd

from sktime.transformations.base import BaseTransformer
from sktime.utils.multiindex import flatten_multiindex
from sktime.utils.warnings import warn


# this function is needed since pandas DataFrame.shift
# seems to have problems with numpy int inside
def _coerce_to_int(obj):
    """Coerces numpy int or list of numpy int to python int."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, list):
        return [_coerce_to_int(x) for x in obj]
    return obj


class Lag(BaseTransformer):
    """Lagging transformer. Lags time series by one or multiple lags.

    Transforms a time series into a lagged version of itself.
    Multiple lags can be provided, as a list.
    Estimator-like wrapper of pandas.shift and integer index lagging.

    Lags can be provided as a simple offset, ``lags``, or pair of (lag count,
    frequency),
    with lag count an int (``lags`` arg) and frequency a ``pandas`` frequency
    descriptor.

    When multiple lags are provided, multiple column concatenated copies of the lagged
    time series will be created.
    Names of columns are lagname__variablename, where lagname describes the lag/freq.

    If data was provided in _fit or _update, Lag transformer memorizes those indices
    and uses them for computing lagged values.
    To use only data seen in transform, use the FitInTransform compositor.

    Parameters
    ----------
    lags : lag offset, or list of lag offsets, optional, default=0 (identity transform)
        a "lag offset" can be one of the following:
        int - number of periods to shift/lag
        time-like: ``DateOffset``, ``tseries.offsets``, or ``timedelta``
            time delta offset to shift/lag
            requires time index of transformed data to be time-like (not int)
        str - time rule from pandas.tseries module, e.g., "EOM"
    freq : frequency descriptor of list of frequency descriptors, optional, default=None
        if passed, must be scalar, or list of equal length to ``lags`` parameter
        elements in ``freq`` correspond to elements in lags
        if i-th element of ``freq`` is not None, i-th element of ``lags`` must be int
            this is called the "corresponding lags element" below
        "frequency descriptor" can be one of the following:
        time-like: ``DateOffset``, ``tseries.offsets``, or ``timedelta``
            multiplied to corresponding ``lags`` element when shifting
        str - offset from pd.tseries module, e.g., "D", "M", or time rule, e.g., "EOM"
    index_out : str, optional, one of "shift", "original", "extend", default="extend"
        determines set of output indices in lagged time series
        "shift" - only shifted indices are retained.
            Will not create NA for single lag, but can create NA for multiple lags.
        "original" - only original indices are retained. Will usually create NA.
        "extend" - both original indices and shifted indices are retained.
            Will usually create NA, possibly many, if shifted/original do not intersect.
    flatten_transform_index : bool, optional (default=True)
        if True, columns of return DataFrame are flat, by "lagname__variablename"
        if False, columns are MultiIndex (lagname, variablename)
        has no effect if return mtype is one without column names
    keep_column_names : bool, optional (default=False)
        has an effect only if ``lags`` contains only a single element
        if True, ensures that column names of ``transform`` output are same as in input,
        i.e., not ``lag_x__varname`` but ``varname``. Overrides
        ``flatten_transform_index``.
    remember_data : bool, optional (default=True)
        if True, memorizes data seen in ``fit``, ``update``, uses it in ``transform``
        if False, only uses data seen in ``transform`` to produce lags
        setting to False ensures faster runtime if only used via ``fit_transform``

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.transformations.lag import Lag
    >>> X = load_airline()

        Single lag will yield a time series with the same variables:
    >>> t = Lag(2)
    >>> Xt = t.fit_transform(X)

        Multiple lags can be provided, this will result in multiple columns:

    >>> t = Lag([2, 4, -1])
    >>> Xt = t.fit_transform(X)

        The default setting of index_out will extend indices either side.
        To ensure that the index remains the same after transform,
        use index_out="original"

    >>> t = Lag([2, 4, -1], index_out="original")
    >>> Xt = t.fit_transform(X)

        The lag transformer may (and usually will) create NAs.
        (except when index_out="shift" and there is only a single lag, or in
        trivial cases). This may need to be handled, e.g., if a subsequent
        pipeline step does not accept NA. To deal with the NAs,
        pipeline with the Imputer:

    >>> from sktime.datasets import load_airline
    >>> from sktime.transformations.impute import Imputer
    >>> from sktime.transformations.lag import Lag
    >>> X = load_airline()
    >>>
    >>> t = Lag([2, 4, -1]) * Imputer("nearest")
    >>> Xt = t.fit_transform(X)
    """

    _tags = {
        "authors": ["fkiraly"],
        "scitype:transform-input": "Series",
        # what is the scitype of X: Series, or Panel
        "scitype:transform-output": "Series",
        # what scitype is returned: Primitives, Series, Panel
        "scitype:instancewise": True,  # is this an instance-wise transform?
        "capability:inverse_transform": False,  # can the transformer inverse transform?
        "capability:multivariate": True,  # can the transformer handle multivariate X?
        "X_inner_mtype": "pd.DataFrame",  # which mtypes do _fit/_predict support for X?
        "y_inner_mtype": "None",  # which mtypes do _fit/_predict support for y?
        "fit_is_empty": False,  # is fit empty and can be skipped? Yes = True
        "transform-returns-same-time-index": False,
        # does transform return have the same time index as input X
        "skip-inverse-transform": True,  # is inverse-transform skipped when called?
        "capability:unequal_length": True,
        "capability:unequal_length:removes": False,
        "capability:missing_values": True,  # can estimator handle missing data?
        "capability:missing_values:removes": False,
        "remember_data": True,  # remember all data seen as _X
        # CI and test flags
        # -----------------
        "tests:core": True,  # should tests be triggered by framework changes?
    }

    # todo: add any hyper-parameters and components to constructor
    def __init__(
        self,
        lags=0,
        freq=None,
        index_out="extend",
        flatten_transform_index=True,
        keep_column_names=False,
        remember_data=True,
    ):
        self.lags = lags
        self.freq = freq
        self.index_out = index_out
        self.flatten_transform_index = flatten_transform_index
        self.keep_column_names = keep_column_names
        self.remember_data = remember_data

        if index_out not in ["shift", "extend", "original"]:
            raise ValueError(
                'index_out must be one of the strings "shift", "extend", "original"'
                f'but found "{index_out}"'
            )

        # _lags and _freq are list-coerced variants of lags, freq
        if not isinstance(lags, list):
            self._lags = [lags]
        else:
            self._lags = lags

        if not isinstance(freq, list):
            # if freq is a single value, expand it to length of lags
            self._freq = [freq] * len(self._lags)
        else:
            self._freq = freq

        msg = "freq must be a list of equal length to lags, or a scalar."
        assert len(self._lags) == len(self._freq), msg

        super().__init__()

        if index_out == "original":
            self.set_tags(**{"transform-returns-same-time-index": True})

        if not remember_data:
            self.set_tags(**{"remember_data": False, "fit_is_empty": True})

    def _yield_shift_params(self):
        """Yield (periods, freq) pairs to pass to pandas.DataFrame.shift."""
        # we need to coerce lags, or shift will break with numpy
        coerced_lags = _coerce_to_int(self._lags)
        for lag, freq in zip(coerced_lags, self._freq):
            if not isinstance(lag, int):
                yield 1, lag
            elif lag is None:
                yield 1, freq
            else:
                yield lag, freq

    def _yield_shift_param_names(self):
        """Yield string representation of (periods, freq) pairs."""
        for lag, freq in self._yield_shift_params():
            if freq is None:
                name = str(lag)
            elif lag is None:
                name = str(freq)
            else:
                name = f"{lag}{freq}"
            name = "lag_" + name
            yield name

    @staticmethod
    def _combine_remembered_data(X, X_prev):
        """Combine X with remembered data X_prev without redundant copies."""
        if X_prev is X:
            return X
        if len(X_prev) == 0 and X.columns.equals(X_prev.columns):
            return X
        if len(X) == 0 and X.columns.equals(X_prev.columns):
            return X_prev
        if (
            len(X) > 0
            and len(X_prev) > 0
            and X.index.is_monotonic_increasing
            and X_prev.index.is_monotonic_increasing
            and X.index.is_unique
            and X_prev.index.is_unique
            and X.index[0] > X_prev.index[-1]
            and X.columns.equals(X_prev.columns)
        ):
            return pd.concat([X_prev, X], axis=0)
        return X.combine_first(X_prev)

    @staticmethod
    def _infer_index_freq_for_shift(index, freq):
        """Infer frequency once for time-index shifting matching upstream logic."""
        if freq is not None:
            return freq
        if hasattr(index, "freq") and index.freq is None:
            freq = pd.infer_freq(index)
        if freq is None and isinstance(index, pd.DatetimeIndex):
            freq = index[:4].to_period().freq
        return freq

    def _transform(self, X, y=None):
        """Transform X and return a transformed version.

        private _transform containing core logic, called from transform

        Parameters
        ----------
        X : pd.DataFrame
            Data to be transformed
        y : ignored, passed for interface compatibility

        Returns
        -------
        pd.DataFrame, transformed version of X
        """
        index_out = self.index_out
        remember_data = self.remember_data

        X_orig_idx = X.index
        X_orig_cols = X.columns
        if remember_data:
            X = self._combine_remembered_data(X, self._X)

        shift_params = list(self._yield_shift_params())
        n_rows = len(X)
        n_cols = X.shape[1]
        n_orig_rows = len(X_orig_idx)
        n_lags = len(shift_params)

        all_int_lags = n_lags > 0 and all(
            isinstance(lag, int) and not isinstance(lag, bool)
            for lag, _ in shift_params
        )
        is_int_idx = pd.api.types.is_integer_dtype(X.index)
        is_dt_idx = isinstance(X.index, pd.DatetimeIndex)
        all_freq_none = all(freq is None for _, freq in shift_params)

        # Fast path 1: index_out == "original" on non-empty unit-step RangeIndex
        # or contiguous fixed-tick DatetimeIndex. Shifting values via Cython
        # X.shift(lag) is equivalent to shifting the index by lag and
        # reindexing onto X_orig_idx, avoiding per-lag copies and reindexing.
        if (
            all_int_lags
            and n_rows > 0
            and n_cols > 0
            and n_orig_rows > 0
            and index_out == "original"
            and X.index.is_monotonic_increasing
            and X_orig_idx.is_monotonic_increasing
            and X.index.is_unique
            and X_orig_idx.is_unique
        ):
            can_direct_shift = False
            orig_offset = 0
            if (
                is_int_idx
                and all_freq_none
                and isinstance(X.index, pd.RangeIndex)
                and isinstance(X_orig_idx, pd.RangeIndex)
                and X.index.step == 1
                and X_orig_idx.step == 1
                and X_orig_idx.start >= X.index.start
                and X_orig_idx.stop <= X.index.stop
            ):
                can_direct_shift = True
                orig_offset = X_orig_idx.start - X.index.start
            elif (
                is_dt_idx
                and X.index.freq is not None
                and isinstance(X.index.freq, pd.tseries.offsets.Tick)
                and X_orig_idx[0] >= X.index[0]
                and X_orig_idx[-1] <= X.index[-1]
                and all(
                    f is None or pd.tseries.frequencies.to_offset(f) == X.index.freq
                    for _, f in shift_params
                )
            ):
                tick_delta = pd.Timedelta(X.index.freq)
                x_span = X.index[-1] - X.index[0]
                orig_span = X_orig_idx[-1] - X_orig_idx[0]
                orig_start_delta = X_orig_idx[0] - X.index[0]
                if (
                    x_span % tick_delta == 0
                    and n_rows == x_span // tick_delta + 1
                    and orig_span % tick_delta == 0
                    and n_orig_rows == orig_span // tick_delta + 1
                    and orig_start_delta % tick_delta == 0
                ):
                    can_direct_shift = True
                    orig_offset = orig_start_delta // tick_delta

            if can_direct_shift:
                lags_int = [lag for lag, _ in shift_params]
                Xt_list = []
                for lag in lags_int:
                    start = orig_offset - lag
                    stop = orig_offset + n_orig_rows - lag
                    if 0 <= start and stop <= n_rows:
                        # All needed rows are in-bounds of X; slicing preserves
                        # non-float dtypes without boundary NaN promotion.
                        if start == 0 and stop == n_rows and X_orig_idx.equals(X.index):
                            Xt_list.append(X.shift(lag))
                        else:
                            Xt_list.append(X.iloc[start:stop].set_axis(X_orig_idx))
                    else:
                        Xt_list.append(X.shift(lag).loc[X_orig_idx])
                lag_names = list(self._yield_shift_param_names())
                Xt = pd.concat(
                    Xt_list, axis=1, keys=lag_names, names=["lag", "variable"]
                )
                if self.flatten_transform_index:
                    Xt.columns = flatten_multiindex(Xt.columns)
                if n_lags == 1 and self.keep_column_names:
                    Xt.columns = X.columns
                if not Xt.index.is_monotonic_increasing:
                    Xt = Xt.sort_index()
                return Xt

        # Fast path 2: index_out == "extend" on non-empty unit-step RangeIndex
        # with integer lags and uniform float64/float32 columns where the true
        # union of supported indices is contiguous and np.nan is exact.
        if (
            all_int_lags
            and all_freq_none
            and n_rows > 0
            and n_cols > 0
            and n_orig_rows > 0
            and index_out == "extend"
            and is_int_idx
            and isinstance(X.index, pd.RangeIndex)
            and X.index.step == 1
            and isinstance(X_orig_idx, pd.RangeIndex)
            and X_orig_idx.step == 1
        ):
            dtypes = X.dtypes
            all_f64 = all(dt == np.dtype(np.float64) for dt in dtypes)
            all_f32 = not all_f64 and all(dt == np.dtype(np.float32) for dt in dtypes)
            if all_f64 or all_f32:
                lags_int = [lag for lag, _ in shift_params]
                s_orig = X_orig_idx.start
                e_orig = X_orig_idx.stop
                orig_len = e_orig - s_orig
                lag_bounds = [
                    (min(s_orig, s_orig + lag), max(e_orig, e_orig + lag))
                    for lag in lags_int
                ]
                # Check that the union of supported intervals is a single
                # contiguous RangeIndex rather than having interior gaps.
                sorted_bounds = sorted(lag_bounds)
                is_contiguous_union = all(abs(lag) <= orig_len for lag in lags_int)
                if is_contiguous_union:
                    cur_hi = sorted_bounds[0][1]
                    for sb, eb in sorted_bounds[1:]:
                        if sb > cur_hi:
                            is_contiguous_union = False
                            break
                        if eb > cur_hi:
                            cur_hi = eb
                if is_contiguous_union:
                    lo = sorted_bounds[0][0]
                    hi = max(eb for _, eb in sorted_bounds)
                    out_idx = pd.RangeIndex(lo, hi, 1, name=X_orig_idx.name)
                    target_dt = (
                        np.dtype(np.float32) if all_f32 else np.dtype(np.float64)
                    )

                    Xt_list = []
                    for lag, (s_lag, e_lag) in zip(lags_int, lag_bounds):
                        # Restrict each lag to its own supported union
                        # [s_lag, e_lag) before concatenation.
                        src_start = max(X.index.start, s_lag - lag)
                        src_stop = min(X.index.stop, e_lag - lag)
                        if src_start < src_stop:
                            df_lo = min(src_start, s_lag)
                            df_hi = max(src_stop, e_lag)
                            n_df = df_hi - df_lo
                            pad_top = src_start - df_lo
                            i0 = src_start - X.index.start
                            i1 = src_stop - X.index.start
                            x_vals = X.iloc[i0:i1].to_numpy(copy=False)
                            padded = np.empty((n_df, n_cols), dtype=target_dt)
                            if pad_top > 0:
                                padded[:pad_top, :] = np.nan
                            padded[pad_top : pad_top + len(x_vals), :] = x_vals
                            tail_start = pad_top + len(x_vals)
                            if tail_start < n_df:
                                padded[tail_start:, :] = np.nan
                            df_pad = pd.DataFrame(padded, columns=X.columns)
                            s = df_pad.shift(lag).iloc[s_lag - df_lo : e_lag - df_lo]
                            if s_lag == lo and e_lag == hi:
                                s = s.set_axis(out_idx)
                            else:
                                s = s.set_axis(
                                    pd.RangeIndex(s_lag, e_lag, 1, name=X_orig_idx.name)
                                ).reindex(out_idx)
                            Xt_list.append(s)
                        else:
                            df_nan = pd.DataFrame(
                                np.full(
                                    (e_lag - s_lag, n_cols), np.nan, dtype=target_dt
                                ),
                                index=pd.RangeIndex(
                                    s_lag, e_lag, 1, name=X_orig_idx.name
                                ),
                                columns=X.columns,
                            )
                            if s_lag != lo or e_lag != hi:
                                df_nan = df_nan.reindex(out_idx)
                            else:
                                df_nan = df_nan.set_axis(out_idx)
                            Xt_list.append(df_nan)

                    lag_names = list(self._yield_shift_param_names())
                    Xt = pd.concat(
                        Xt_list, axis=1, keys=lag_names, names=["lag", "variable"]
                    )
                    if self.flatten_transform_index:
                        Xt.columns = flatten_multiindex(Xt.columns)
                    if n_lags == 1 and self.keep_column_names:
                        Xt.columns = X.columns
                    return Xt

        # General path: infer DatetimeIndex frequency once (reusing X.index.freq
        # when already set), avoid redundant X.copy() via CoW set_axis, and skip
        # sort_index when already sorted.
        inferred_dt_freq = None
        if is_dt_idx and any(
            isinstance(lag, int) and freq is None for lag, freq in shift_params
        ):
            inferred_dt_freq = (
                X.index.freq
                if hasattr(X.index, "freq") and X.index.freq is not None
                else self._infer_index_freq_for_shift(X.index, None)
            )

        Xt_list = []
        for lag, freq in shift_params:
            # need to deal separately with RangeIndex
            # because shift always cuts off the end values
            if isinstance(lag, int) and is_int_idx:
                X_orig_idx_shifted = X_orig_idx + lag
                if X_orig_idx is X.index:
                    Xt = X.set_axis(X_orig_idx_shifted)
                else:
                    Xt = X.set_axis(X.index + lag)
            elif isinstance(lag, int) and is_dt_idx:
                eff_freq = inferred_dt_freq if freq is None else freq
                X_orig_idx_shifted = X_orig_idx.shift(periods=lag, freq=eff_freq)
                if X_orig_idx is X.index:
                    Xt = X.set_axis(X_orig_idx_shifted)
                else:
                    Xt = X.set_axis(X.index.shift(periods=lag, freq=eff_freq))
            else:
                eff_freq = self._infer_index_freq_for_shift(X.index, freq)
                X_orig_idx_shifted = X_orig_idx.shift(periods=lag, freq=eff_freq)
                if isinstance(lag, int) and eff_freq is None:
                    eff_freq = "infer"
                Xt = X.shift(periods=lag, freq=eff_freq)
            # sub-set to original plus shifted, if "extend"
            # this is necessary, because we added indices from _X above
            if index_out == "extend":
                X_orig_idx_extended = X_orig_idx_shifted.union(X_orig_idx)
                Xt = Xt.reindex(X_orig_idx_extended)
            # sub-set to original, if "original"
            if index_out == "original":
                Xt = Xt.reindex(X_orig_idx)
            # sub-set to shifted index, if "shifted"
            # this is necessary if we added indices from _X above
            if index_out == "shift" and remember_data:
                Xt = Xt.loc[X_orig_idx_shifted]

            Xt_list.append(Xt)

        lag_names = self._yield_shift_param_names()
        Xt = pd.concat(Xt_list, axis=1, keys=lag_names, names=["lag", "variable"])
        if self.flatten_transform_index:
            Xt.columns = flatten_multiindex(Xt.columns)
        if len(shift_params) == 1 and self.keep_column_names:
            Xt.columns = X_orig_cols

        # some pandas versions do not sort index automatically after concat
        # so removing will break specific pandas versions
        if not Xt.index.is_monotonic_increasing:
            Xt = Xt.sort_index()

        return Xt

    # todo: consider implementing this, optional
    # if not implementing, delete the _inverse_transform method
    # inverse transform exists only if transform does not change scitype
    #  i.e., Series transformed to Series
    def _inverse_transform(self, X, y=None):
        """Inverse transform, inverse operation to transform.

        private _inverse_transform containing core logic, called from inverse_transform

        Parameters
        ----------
        X : pd.DataFrame
            Data to be inverse transformed
        y : ignored, passed for interface compatibility

        Returns
        -------
        pd.DataFrame, inverse transformed version of X
        """
        # implement here
        # IMPORTANT: avoid side effects to X, y
        #
        # type conventions are exactly those in _transform, reversed
        #
        # for example: if transform-output is "Series":
        #  return should be of same mtype as input, X_inner_mtype
        #  if multiple X_inner_mtype are supported, ensure same input/output
        #
        # todo: add the return mtype/scitype to the docstring, e.g.,
        #  Returns
        #  -------
        #  X_inv_transformed : Series of mtype pd.DataFrame
        #       inverse transformed version of X

    def _update(self, X, y=None):
        """Update transformer with X and y.

        private _update containing the core logic, called from update

        Parameters
        ----------
        X : pd.DataFrame
            Data to update transformer with
        y : ignored, passed for interface compatibility

        Returns
        -------
        self: reference to self
        """
        return self

    # todo: return default parameters, so that a test instance can be created
    #   required for automated unit and integration testing of estimator
    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.
            There are currently no reserved values for transformers.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        params1 = {"lags": 2, "index_out": "original"}
        params2 = {"lags": [-1, 4]}
        params3 = {"lags": [0, 1, -1], "index_out": "shift"}

        return [params1, params2, params3]


class ReducerTransform(BaseTransformer):
    """Transformer for forecasting reduction. Prepares tabular X/y via lag and trafos.

    Parameters
    ----------
    window_length : int, optional, default=0
        window length used in the reduction algorithm

    lags : lag offset, or list of lag offsets, optional, default=0 (identity transform)
        a "lag offset" can be one of the following:
        int - number of periods to shift/lag
        time-like: ``DateOffset``, ``tseries.offsets``, or ``timedelta``
            time delta offset to shift/lag
            requires time index of transformed data to be time-like (not int)
        str - time rule from pandas.tseries module, e.g., "EOM"

    freq : frequency descriptor of list of frequency descriptors, optional, default=None
        if passed, must be scalar, or list of equal length to ``lags`` parameter
        elements in ``freq`` correspond to elements in lags
        if i-th element of ``freq`` is not None, i-th element of ``lags`` must be int
            this is called the "corresponding lags element" below
        "frequency descriptor" can be one of the following:
        time-like: ``DateOffset``, ``tseries.offsets``, or ``timedelta``
            multiplied to corresponding ``lags`` element when shifting
        str - offset from pd.tseries module, e.g., "D", "M", or time rule, e.g., "EOM"
    shifted_vars : None
    shifted_vars_lag : 0
    shifted_vars_freq :

    transformers : sktime series-to-series transformer, or list thereof
        Additional transformations applied to ``y``.
        These are added to the lags, as separate columns in the output,
        and not applied to the lagged data.

    impute_method : str, None, or sktime transformation, optional
        Imputation method to use for missing values in the lagged data

        * default="bfill"
        * if str, admissible strings are of ``Imputer.method`` parameter, see there.
          To pass further parameters, pass the ``Imputer`` transformer directly,
          as described below.
        * if sktime transformer, this transformer is applied to the lagged data.
          This needs to be a transformer that removes missing data, and can be
          an ``Imputer``.
        * if None, no imputation is done when applying ``Lag`` transformer

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.transformations.lag import Lag
    >>> X = load_airline()

    Single lag will yield a time series with the same variables:

    >>> t = Lag(2)
    >>> Xt = t.fit_transform(X)

    Multiple lags can be provided, this will result in multiple columns:

    >>> t = Lag([2, 4, -1])
    >>> Xt = t.fit_transform(X)

    The default setting of index_out will extend indices either side.
    To ensure that the index remains the same after transform, use index_out="original"

    >>> t = Lag([2, 4, -1], index_out="original")
    >>> Xt = t.fit_transform(X)

    The lag transformer may (and usually will) create NAs.
    (except when index_out="shift" and there is only a single lag, or in trivial cases)
    This may need to be handled, e.g., if a subsequent pipeline step does not accept NA.
    To deal with the NAs, pipeline with the Imputer:

    >>> from sktime.datasets import load_airline
    >>> from sktime.transformations.impute import Imputer
    >>> from sktime.transformations.lag import Lag
    >>> X = load_airline()
    >>>
    >>> t = Lag([2, 4, -1]) * Imputer("nearest")
    >>> Xt = t.fit_transform(X)
    """

    _tags = {
        "scitype:transform-input": "Series",
        # what is the scitype of X: Series, or Panel
        "scitype:transform-output": "Series",
        # what scitype is returned: Primitives, Series, Panel
        "scitype:instancewise": True,  # is this an instance-wise transform?
        "capability:inverse_transform": False,  # can the transformer inverse transform?
        "capability:multivariate": True,  # can the transformer handle multivariate X?
        "X_inner_mtype": "pd.DataFrame",  # which mtypes do _fit/_predict support for X?
        "y_inner_mtype": "pd.DataFrame",  # which mtypes do _fit/_predict support for y?
        "fit_is_empty": False,  # is fit empty and can be skipped? Yes = True
        "transform-returns-same-time-index": False,
        # does transform return have the same time index as input X
        "skip-inverse-transform": True,  # is inverse-transform skipped when called?
        "capability:unequal_length": True,
        "capability:unequal_length:removes": False,
        "capability:missing_values": True,  # can estimator handle missing data?
        "capability:missing_values:removes": False,
    }

    # todo: add any hyper-parameters and components to constructor
    def __init__(
        self,
        lags=0,
        freq=None,
        shifted_vars=None,
        shifted_vars_lag=0,
        shifted_vars_freq=None,
        transformers=None,
        impute_method="bfill",
    ):
        self.lags = lags
        self.freq = freq
        self.shifted_vars = shifted_vars
        self.shifted_vars_lag = shifted_vars_lag
        self.shifted_vars_freq = shifted_vars_freq
        self.transformers = transformers
        self.impute_method = impute_method

        if isinstance(impute_method, str):
            from sktime.transformations.impute import Imputer

            self._impute_method = Imputer(method=impute_method)
        elif impute_method is None:
            self._impute_method = None
        elif isinstance(impute_method, BaseTransformer):
            self._impute_method = impute_method.clone()
        else:
            raise ValueError(
                f"Error in ReducerTransform, "
                f"impute_method must be str, None, or sktime transformer, "
                f"but found {impute_method}"
            )

        # _lags and _freq are list-coerced variants of lags, freq
        if isinstance(lags, int):
            self._lags = list(range(lags))
        else:
            self._lags = lags

        super().__init__()

    def _fit(self, X, y=None):
        """Fit transformer to X and y.

        private _fit containing the core logic, called from fit

        Parameters
        ----------
        X : pd.DataFrame
            Data to fit transform to
        y : ignored, passed for interface compatibility

        Returns
        -------
        self: reference to self
        """
        from sktime.transformations.compose import FeatureUnion, YtoX

        impute_method = self._impute_method
        lags = self._lags
        freq = self.freq

        # edge case of no reduction features - prepare to return all-zeros matrix
        if len(lags) == 0 and y is None:
            warn(
                "no lags specified and no exogenous data present, "
                "empty reduction X. Returning all-zeros X.",
                obj=self,
            )
            self.trafo_ = 0
            return self

        transformers = []

        if len(lags) > 0:
            t = Lag(lags=lags, freq=freq, index_out="original", keep_column_names=True)
            transformers += [("Lag", t)]
        if y is not None:
            exog_t = YtoX()
            if self.shifted_vars_lag != 0:
                lag = self.shifted_vars_lag
                freq = self.shifted_vars_freq
                exog_t = exog_t * Lag(
                    lags=lag, freq=freq, index_out="original", keep_column_names=True
                )
            transformers += [("exog", exog_t)]
        if self.transformers is not None:
            transformers += self.transformers
        t = FeatureUnion(transformers, flatten_transform_index=False)

        if impute_method is not None:
            t = t * impute_method

        self.trafo_ = t.fit(X=X, y=y)

        return self

    def _transform(self, X, y=None):
        """Transform X and return a transformed version.

        private _transform containing core logic, called from transform

        Parameters
        ----------
        X : pd.DataFrame
            Data to be transformed
        y : ignored, passed for interface compatibility

        Returns
        -------
        pd.DataFrame, transformed version of X
        """
        # treat edge case of empty reduction matrix: return all-zeros
        if self.trafo_ == 0:
            return pd.DataFrame(0, index=X.index, columns=["zero"])

        Xt = self.trafo_.transform(X=X, y=y)

        varnames = Xt.columns.get_level_values(1)
        if varnames.is_unique:
            Xt.columns = Xt.columns.droplevel(0)
            Xt.columns.name = None
        else:
            duplicates = list(varnames[varnames.duplicated()])
            warn(
                f"duplicate variable names found in ReducerTransform: {duplicates}, "
                "returning variables with transformer name prefix",
                obj=self,
            )
            Xt.columns = flatten_multiindex(Xt.columns)

        Xt = Xt.loc[Xt.index.intersection(X.index)]
        return Xt

    def _update(self, X, y=None):
        """Update transformer with X and y.

        private _update containing the core logic, called from update

        Parameters
        ----------
        X : pd.DataFrame
            Data to update transformer with
        y : ignored, passed for interface compatibility

        Returns
        -------
        self: reference to self
        """
        self.trafo_.update(X=X, y=y)
        return self

    # todo: return default parameters, so that a test instance can be created
    #   required for automated unit and integration testing of estimator
    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.
            There are currently no reserved values for transformers.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        params1 = {"lags": 2}

        params2 = {"lags": [1, 3, 5, 7], "impute_method": "ffill"}

        return [params1, params2]
