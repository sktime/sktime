# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Fourier features for time series with long/complex seasonality."""

__author__ = ["ltsaprounis", "blazingbhavneek"]

import warnings

import numpy as np
import pandas as pd
from numpy.fft import rfft

from sktime.transformations.base import BaseTransformer
from sktime.utils.datetime import _to_offset_compat

_UNIT_OFFSET_TYPES = (
    pd.offsets.Day,
    pd.offsets.Hour,
    pd.offsets.Minute,
    pd.offsets.Second,
    pd.offsets.Milli,
    pd.offsets.Micro,
)

_DATETIME_UNIT_RANK = {"ns": 0, "us": 1, "ms": 2, "s": 3}

# Target L2-resident tile size (in float64 elements) for tiled trig evaluation
_FOURIER_TILE_ELEMENTS = 131072


class FourierFeatures(BaseTransformer):
    r"""Fourier Features for time series seasonality.

    Fourier Series terms can be used as explanatory variables for the cases of multiple
    seasonal periods and or complex / long seasonal periods [1]_, [2]_. For every
    seasonal period, :math:`sp` and fourier term :math:`k` pair there are 2 fourier
    terms sin_sp_k and cos_sp_k:
        - sin_sp_k = :math:`sin(\frac{2 \pi k t}{sp})`
        - cos_sp_k = :math:`cos(\frac{2 \pi k t}{sp})`

    Where :math:`t` is the elapsed time since the beginning of the seasonal period and
    :math:`sp` the total time of the seasonal period.

    The transformed output is a series that contains all requested Fourier terms.

    Warning: the output will contain only the Fourier terms under default settings,
    and discard the original columns of the input data, to avoid multiplication
    of the original data in a pipeline or ``FeatureUnion``.
    To keep the original columns, set ``keep_original_columns=True``.

    Names of the columns are generated as follows:
    additional columns with the naming convention stated above (sin_sp_k and cos_sp_k).
    The numbers of Fourier terms :math:`K` in the fourier_terms_list
    determines the number of Fourier terms that will be used for each seasonal period,
    i.e., Fourier terms :math:`k = 1\dots K` (integers), cos and sine, will be generated
    for the seasonality :math:`sp` at the same list index.
    For example, consider sp_list = [12, "Y"] and fourier_terms_list = [2, 1].
    This says that we compute 2 (2 cos, 2 sine) Fourier terms for
    seasonality 12 periods, and 1 Fourier term (1 cos and 1 sine)
    for seasonality 1 year.
    The transformed series will then have columns with the following names:
    "cos_12_1", "sin_12_1", "cos_12_2", "sin_12_2", "cos_Y_1", "sin_Y_1"

    The implementation is based on the fourier function from the R forecast package [3]_

    Parameters
    ----------
    sp_list : List[float and/or str]
        List of seasonal periods. Can be defined with the following options:

        * | float : Periodicity defined as number of timesteps since the beginning of
            the data seen in ``fit``.

        * | string : Periodicity defined as a column name in X that contains the
            :math:`t/sp` values.

        * | string : Periodicity defined as a pandas period alias:
            https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#period-aliases

    fourier_terms_list : List[int]
        List of number of fourier terms (:math:`K`) per corresponding (:math:`sp`); each
        :math:`K` matches to one :math:`sp` of the sp_list. For example, if sp_list =
        [7, "Y"] and fourier_terms_list = [3, 9], the seasonality of 7 timesteps will
        have 3 sin_sp_k and 3 cos_sp_k fourier terms and the yearly seasonality "Y" will
        have 9 sin_sp_k and 9 cos_sp_k fourier terms.
    freq : str, optional, default = None
        Only used when X has a pd.DatetimeIndex without a specified frequency.
        Specifies the frequency of the index of your data. The string should
        match a pandas offset alias:

        https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#offset-aliases
    keep_original_columns : boolean, optional, default=False
        Keep original columns in X passed to ``.transform()``

    References
    ----------
    .. [1] Hyndsight - Forecasting with long seasonal periods:
        https://robjhyndman.com/hyndsight/longseasonality/
    .. [2] Hyndman, R.J., & Athanasopoulos, G. (2021) Forecasting: principles and
        practice, 3rd edition, OTexts: Melbourne, Australia. OTexts.com/fpp3.
        Accessed on August 14th 2022.
    .. [3] https://pkg.robjhyndman.com/forecast/reference/fourier.html

    Examples
    --------
    >>> from sktime.transformations.fourier import FourierFeatures
    >>> from sktime.datasets import load_airline
    >>> y = load_airline()
    >>> transformer = FourierFeatures(sp_list=[12, "Y"], fourier_terms_list=[4, 1])
    >>> y_hat = transformer.fit_transform(y)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["ltsaprounis", "blazingbhavneek"],
        # estimator type
        # --------------
        "scitype:transform-input": "Series",
        # what is the scitype of X: Series, or Panel
        "scitype:transform-output": "Series",
        # what scitype is returned: Primitives, Series, Panel
        "scitype:transform-labels": "None",
        # what is the scitype of y: None (not needed), Primitives, Series, Panel
        "scitype:instancewise": True,  # is this an instance-wise transform?
        "capability:inverse_transform": False,  # can the transformer inverse transform?
        "capability:multivariate": True,  # can the transformer handle multivariate X?
        "X_inner_mtype": "pd.DataFrame",  # which mtypes do _fit/_predict support for X?
        # this can be a Panel mtype even if transform-input is Series, vectorized
        "y_inner_mtype": "None",  # which mtypes do _fit/_predict support for y?
        "requires_y": False,  # does y need to be passed in fit?
        "enforce_index_type": [
            pd.PeriodIndex,
            pd.DatetimeIndex,
        ],  # index type that needs to be enforced
        # in X/y
        "fit_is_empty": False,  # is fit empty and can be skipped? Yes = True
        "X-y-must-have-same-index": False,  # can estimator handle different X/y index?
        "transform-returns-same-time-index": True,
        # does transform return have the same time index as input X
        "skip-inverse-transform": True,  # is inverse-transform skipped when called?
        "capability:unequal_length": False,
        # can the transformer handle unequal length time series (if passed Panel)?
        "capability:unequal_length:removes": False,
        # is transform result always guaranteed to be equal length (and series)?
        #   not relevant for transformers that return Primitives in transform-output
        "capability:missing_values": False,  # can estimator handle missing data?
        # todo: rename to capability:missing_values
        "capability:missing_values:removes": False,
        # is transform result always guaranteed to contain no missing values?
        # testing configuration
        # ---------------------
        "tests:skip_by_name": [
            "test_categorical_y_raises_error",
            "test_categorical_X_passes",
        ],  # estimator works for categorical X, but test parameters are not compatible
    }

    def __init__(
        self,
        sp_list: list[float],
        fourier_terms_list: list[int],
        freq: str | None = None,
        keep_original_columns: bool | None = False,
    ):
        self.sp_list = sp_list
        self.fourier_terms_list = fourier_terms_list
        self.freq = freq
        self.keep_original_columns = keep_original_columns

        if len(self.sp_list) != len(self.fourier_terms_list):
            raise ValueError(
                "In FourierFeatures the length of the sp_list needs to be equal "
                "to the length of fourier_terms_list."
            )

        for i in range(len(self.sp_list)):
            if (
                not isinstance(sp_list[i], str)
                and sp_list[i] / fourier_terms_list[i] < 1
            ):
                raise ValueError(
                    "In FourierFeatures the number of each element of "
                    "fourier_terms_list needs to be lower from the corresponding "
                    "element of the sp_list"
                )

        super().__init__()

    def _fit(self, X, y=None):
        """Fit transformer to X and y.

        private _fit containing the core logic, called from fit

        Parameters
        ----------
        X : Series or Panel of mtype X_inner_mtype
            if X_inner_mtype is list, _fit must support all types in it
            Data to fit transform to
        y : Series or Panel of mtype y_inner_mtype, default=None
            Additional data, e.g., labels for transformation

        Returns
        -------
        self: reference to self
        """
        # Create the sp, k pairs
        # Don't add pairs where the coefficient k/sp already exists
        self.sp_k_pairs_list_ = []
        coefficient_list = []
        for i, sp in enumerate(self.sp_list):
            for k in range(1, self.fourier_terms_list[i] + 1):
                if not isinstance(sp, str):  # periodicity sp relative to start
                    coef = k / sp
                    if coef not in coefficient_list:
                        coefficient_list.append(coef)
                        self.sp_k_pairs_list_.append((sp, k))
                    else:
                        warnings.warn(
                            f"The terms sin_{sp}_{k} and cos_{sp}_{k} from "
                            "FourierFeatures will be skipped because the resulting "
                            "coefficient already exists from other seasonal period, "
                            "fourier term pairs.",
                            stacklevel=2,
                        )
                else:  # periodicity sp from offset string or X column
                    self.sp_k_pairs_list_.append((sp, k))

        time_index = X.index
        self.min_t_ = None
        has_numeric_sp = any(not isinstance(sp, str) for sp, _ in self.sp_k_pairs_list_)

        if isinstance(time_index, pd.DatetimeIndex):
            # Chooses first non None value
            self.freq_ = time_index.freq or self.freq or pd.infer_freq(time_index)
            if self.freq_ is None:
                raise ValueError("X has no known frequency and none is supplied")
            if (
                self.freq is not None
                and self.freq_ == time_index.freq
                and self.freq_ != self.freq
            ):
                warnings.warn(
                    f"Using frequency from index: {time_index.freq}, which "
                    f"does not match the frequency given:{self.freq}.",
                    stacklevel=2,
                )
            if has_numeric_sp:
                time_index = time_index.to_period(_get_period_freq(self.freq_))

        if has_numeric_sp:
            # this is used to make sure that time t is calculated with reference to
            # the data passed on fit
            # store the integer form of the minimum date in the period index
            self.min_t_ = np.min(time_index.astype("int64"))

        return self

    def _transform(self, X, y=None):
        """Transform X and return a transformed version.

        private _transform containing core logic, called from transform

        Parameters
        ----------
        X : Series or Panel of mtype X_inner_mtype
            if X_inner_mtype is list, _transform must support all types in it
            Data to be transformed
        y : Series or Panel of mtype y_inner_mtype, default=None
            Additional data, e.g., labels for transformation

        Returns
        -------
        transformed version of X
        """
        pairs = self.sp_k_pairs_list_
        n = len(X)

        # Preserve first-seen column positions for duplicate (sp, k) pairs
        # (e.g., repeated string periods such as sp_list=["M", "M"]).
        cols = []
        pair_pos = {}
        unique_entries = []
        for sp, k in pairs:
            sin_name = f"sin_{sp}_{k}"
            cos_name = f"cos_{sp}_{k}"
            key = (sin_name, cos_name)
            if key not in pair_pos:
                col_idx = len(cols)
                cols.append(sin_name)
                cols.append(cos_name)
                pair_pos[key] = col_idx
                unique_entries.append((sp, k, col_idx))

        if n == 0 or not unique_entries:
            X_transformed = pd.DataFrame(index=X.index, columns=cols, dtype=np.float64)
            if self.keep_original_columns:
                X_transformed = pd.concat([X, X_transformed], axis=1, copy=True)
            return X_transformed

        # Group harmonics by seasonal period sp so offset fractions and index
        # conversions are computed once per unique period rather than once per k,
        # while retaining each harmonic's original output column position.
        unique_sps = {}
        sp_groups = []
        for sp, k, col_idx in unique_entries:
            if sp not in unique_sps:
                grp = (sp, [(k, col_idx)])
                unique_sps[sp] = grp
                sp_groups.append(grp)
            else:
                unique_sps[sp][1].append((k, col_idx))

        has_numeric = any(not isinstance(sp, str) for sp, _ in sp_groups)
        has_offset = any(
            isinstance(sp, str) and sp not in X.columns for sp, _ in sp_groups
        )

        if has_numeric:
            if isinstance(X.index, pd.DatetimeIndex):
                time_index = X.index.to_period(_get_period_freq(self.freq_))
            else:
                time_index = X.index
            int_index = (time_index.astype("int64") - self.min_t_).to_numpy(
                dtype=np.float64, copy=False
            )
        else:
            int_index = None

        datetime_index = None
        if has_offset:
            datetime_index = (
                X.index.to_timestamp()
                if isinstance(X.index, pd.PeriodIndex)
                else X.index
            )

        group_specs = []
        for sp, entries in sp_groups:
            if not isinstance(sp, str):
                arr = int_index
                specs = [(2.0 * k * np.pi / sp, col_idx) for k, col_idx in entries]
            elif sp in X.columns:
                arr = X[sp].to_numpy(dtype=np.float64, copy=False)
                specs = [(2.0 * k * np.pi, col_idx) for k, col_idx in entries]
            else:
                arr = self._offset_frac_since_prev_offset(
                    datetime_index=datetime_index,
                    period_str=sp,
                )
                specs = [(2.0 * k * np.pi, col_idx) for k, col_idx in entries]
            group_specs.append((arr, specs))

        n_cols = len(cols)
        tile_rows = max(256, min(n, _FOURIER_TILE_ELEMENTS // max(n_cols, 1)))
        out = np.empty((n, n_cols), dtype=np.float64)
        ang_buf = np.empty((tile_rows,), dtype=np.float64)
        tile_buf = np.empty((n_cols, tile_rows), dtype=np.float64)

        for r0 in range(0, n, tile_rows):
            r1 = min(r0 + tile_rows, n)
            m = r1 - r0
            ang = ang_buf[:m]
            for arr, specs in group_specs:
                seg = arr[r0:r1]
                for sc, col_idx in specs:
                    np.multiply(seg, sc, out=ang)
                    np.sin(ang, out=tile_buf[col_idx, :m])
                    np.cos(ang, out=tile_buf[col_idx + 1, :m])
            out[r0:r1] = tile_buf[:, :m].T

        X_transformed = pd.DataFrame(out, index=X.index, columns=cols, copy=False)

        if self.keep_original_columns:
            X_transformed = pd.concat([X, X_transformed], axis=1, copy=True)

        return X_transformed

    def _offset_frac_since_prev_offset(self, datetime_index, period_str):
        """Get time passed as fraction of the current period.

        Parameters
        ----------
        datetime_index : pandas DatetimeIndex
        period_str : pandas period str
            Cannot contain digits

        Returns
        -------
        numpy array containing the time passed between [previous offset, next offset)
        as fraction in the interval [0, 1) for every datetime in datetimes
        """
        if len(datetime_index) == 0:
            return np.empty(0, dtype=np.float64)

        offset = _to_offset_compat(period_str)
        offset_td = pd.to_timedelta(offset, errors="coerce")

        # For single-unit fixed-duration offsets on tz-naive indices (D, h, min,
        # s, ms, us), pd.date_range(min - offset, max + offset, freq=offset) is an
        # exact arithmetic grid starting at origin = min - offset with step = offset.
        if (
            isinstance(datetime_index, pd.DatetimeIndex)
            and datetime_index.tz is None
            and not datetime_index.hasnans
            and isinstance(offset, _UNIT_OFFSET_TYPES)
            and offset.n == 1
            and pd.notna(offset_td)
            and offset_td > pd.Timedelta(0)
        ):
            unit = getattr(datetime_index, "unit", "ns")
            if unit == "ns":
                period_int = offset_td.value
                exact = period_int > 0
            else:
                td_in_unit = offset_td.as_unit(unit)
                period_int = td_in_unit._value
                exact = period_int > 0 and offset_td == td_in_unit
            if exact:
                dt_int = datetime_index.asi8
                origin_mod = (int(dt_int.min()) - period_int) % period_int
                rem = ((dt_int % period_int) - origin_mod) % period_int
                return rem / period_int

        offset_boundaries = pd.date_range(
            start=datetime_index.min() - offset,
            end=datetime_index.max() + offset,
            freq=offset,
            tz=datetime_index.tz,
        )

        # date_range created with offsets <= 1day have boundaries on the first
        # moment of the new period, but date_range created with offsets > 1day
        # have boundaries on the last day of the period rather than the desired
        # first day of new period. workaround: shift by 1 day
        if not offset_td <= pd.Timedelta(days=1):
            offset_boundaries = offset_boundaries + pd.Timedelta(days=1)

        if (
            hasattr(offset_boundaries, "as_unit")
            and hasattr(datetime_index, "as_unit")
            and offset_boundaries.unit != datetime_index.unit
        ):
            unit = min(
                (offset_boundaries.unit, datetime_index.unit),
                key=_DATETIME_UNIT_RANK.__getitem__,
            )
            dt_int = datetime_index.as_unit(unit).asi8
            ob_int = offset_boundaries.as_unit(unit).asi8
        else:
            dt_int = datetime_index.asi8
            ob_int = offset_boundaries.asi8

        idx = np.searchsorted(ob_int, dt_int, side="right")
        prev = ob_int[idx - 1]
        nxt = ob_int[idx]
        period = nxt - prev
        rem = ((dt_int % period) - (prev % period)) % period
        return rem / period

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
        params = [
            {"sp_list": [12], "fourier_terms_list": [4]},
            {"sp_list": [12, 6.2], "fourier_terms_list": [3, 4]},
            {"sp_list": ["Y"], "fourier_terms_list": [4]},
            {"sp_list": ["Y", "Q"], "fourier_terms_list": [3, 4]},
        ]
        return params


def _get_period_freq(freq):
    """Coerce a frequency to one accepted by ``to_period``.

    Periods have no start/end variant, and pandas 3 no longer accepts begin
    offsets such as ``MonthBegin`` in ``to_period``, use the period alias instead.
    """
    if isinstance(freq, pd.offsets.MonthBegin):
        return f"{freq.n}M"
    if isinstance(freq, pd.offsets.QuarterBegin):
        return f"{freq.n}Q"
    if isinstance(freq, pd.offsets.YearBegin):
        return f"{freq.n}Y"
    return freq


class FourierTransform(BaseTransformer):
    r"""Simple Fourier transform for time series.

    The implementation is based on the real fast fourier transform from numpy.fft.rfft
    Returns pd.Series of amplitudes of integer range frequencies.
    Even-Sampling of data is assumed and frequency range converted to integer.

    Examples
    --------
    >>> from sktime.transformations.fourier import FourierTransform
    >>> from sktime.datasets import load_airline
    >>> X = load_airline()
    >>> transformer = FourierTransform()
    >>> X_ft = transformer.fit_transform(X)
    """

    _tags = {
        "scitype:transform-input": "Series",
        "scitype:transform-output": "Series",
        "scitype:instancewise": True,
        "scitype:transform-labels": "None",
        "X_inner_mtype": "pd.Series",
        "y_inner_mtype": "None",
        "capability:multivariate": False,
        "requires_y": False,
        "fit_is_empty": True,
        "capability:inverse_transform": False,
        "capability:unequal_length": True,
        "capability:missing_values": False,
        "capability:categorical_in_X": False,
    }

    def __init__(self):
        super().__init__()

    def _transform(self, X, y=None):
        """Transform X and return a transformed version.

        private _transform containing core logic, called from transform

        Parameters
        ----------
        X : Series mtype X_inner_mtype

        Returns
        -------
        transformed version of X
        """
        # numpy.fft methods
        dft_seq = np.abs(rfft(X))

        # Combining the arrays to Pandas Series
        Y = pd.Series(dft_seq[1:])
        return Y
