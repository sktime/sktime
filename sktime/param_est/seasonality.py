# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Parameter estimators for seasonality."""

__author__ = ["fkiraly", "blazingbhavneek", "hass-nation"]
__all__ = ["SeasonalityACF", "SeasonalityPeriodogram", "SeasonalityCanovaHansen"]

import numpy as np

from sktime.param_est.base import BaseParamFitter
from sktime.utils.warnings import warn


class SeasonalityACF(BaseParamFitter):
    """Find candidate seasonality parameter using autocorrelation function CI.

    Uses ``statsmodels.tsa.stattools.act`` for computing the autocorrelation function,
    and uses its testing functionality to determine candidate seasonality parameters.
    ("seasonality parameter" are integer lags, and abbreviated by sp, below)

    Obtains confidence intervals at a significance level, and returns lags
    with significant positive auto-correlation, ordered by lower confidence limit.

    Note: this should be applied to stationary series.
        Quick stationarity transformation can be achieved by differencing.
        See also: Differencer

    Parameters
    ----------
    candidate_sp : None, int or list of int, optional, default = None
        candidate sp to test, and to restrict tests to; ints must be 2 or larger
        if None, will test all integer lags between 2 and ``nlags`` (inclusive)
    p_threshold : float, optional, default=0.05
        significance threshold to apply in testing for seasonality
    adjusted : bool, optional, default=False
        If True, then denominators for autocovariance are n-k, otherwise n.
    nlags : int, optional, default=None
        Number of lags to compute autocorrelations for and select from.
        At default None, uses ``min(10 * np.log10(nobs), nobs - 1)``.
        Will be ignored if ``candidate_sp`` is provided.
    fft : bool, optional, default=True
        If True, computes the ACF via FFT.
    missing : str, ["none", "raise", "conservative", "drop"], optional, default="none"
        Specifies how NaNs are to be treated.
        "none" performs no checks.
        "raise" raises an exception if NaN values are found.
        "drop" removes the missing observations and treats non-missing as contiguous.
        "conservative" computes the autocovariance using nan-ops so that nans are
            removed when computing the mean and cross-products that are used to
            estimate the autocovariance. When using "conservative",
            n is set to the number of non-missing observations.

    Attributes
    ----------
    sp_ : int, seasonality period at lowest p-level, if any sub-threshold, else 1
        if ``candidate_sp`` is passed, will be in ``candidate_sp`` or 1
    sp_significant_ : list of int, seasonality periods with sub-threshold p-levels
        ordered increasingly by p-level. Empty list, not [1], if none are sub-threshold

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.param_est.seasonality import SeasonalityACF
    >>>
    >>> X = load_airline().diff()[1:]  # doctest: +SKIP
    >>> sp_est = SeasonalityACF()  # doctest: +SKIP
    >>> sp_est.fit(X)  # doctest: +SKIP
    SeasonalityACF(...)
    >>> sp_est.get_fitted_params()["sp"]  # doctest: +SKIP
    12
    >>> sp_est.get_fitted_params()["sp_significant"]  # doctest: +SKIP
    array([12, 11])

    Series should be stationary before applying ACF.
    To pipeline SeasonalityACF with the Differencer, use the ParamFitterPipeline:

    >>> from sktime.datasets import load_airline
    >>> from sktime.param_est.seasonality import SeasonalityACF
    >>> from sktime.transformations.difference import Differencer
    >>>
    >>> X = load_airline()  # doctest: +SKIP
    >>> sp_est = Differencer() * SeasonalityACF()  # doctest: +SKIP
    >>> sp_est.fit(X)  # doctest: +SKIP
    ParamFitterPipeline(...)
    >>> sp_est.get_fitted_params()["sp"]  # doctest: +SKIP
    12
    >>> sp_est.get_fitted_params()["sp_significant"]  # doctest: +SKIP
    array([12, 11])
    """

    _tags = {
        "authors": "fkiraly",
        "X_inner_mtype": "pd.Series",  # which types do _fit/_predict, support for X?
        "scitype:X": "Series",  # which X scitypes are supported natively?
        "capability:missing_values": True,  # can estimator handle missing data?
        "capability:multivariate": False,  # can estimator handle multivariate data?
        "python_dependencies": "statsmodels",
    }

    def __init__(
        self,
        candidate_sp=None,
        p_threshold=0.05,
        adjusted=False,
        nlags=None,
        fft=True,
        missing="none",
    ):
        self.candidate_sp = candidate_sp
        self.p_threshold = p_threshold
        self.adjusted = adjusted
        self.nlags = nlags
        self.fft = fft
        self.missing = missing
        super().__init__()

    def _fit(self, X):
        """Fit estimator and estimate parameters.

        private _fit containing the core logic, called from fit

        Writes to self:
            Sets fitted model attributes ending in "_".

        Parameters
        ----------
        X : guaranteed to be of a type in self.get_tag("X_inner_mtype")
            Time series to which to fit the estimator.

        Returns
        -------
        self : reference to self
        """
        from statsmodels.tsa.stattools import acf

        p_threshold = self.p_threshold
        adjusted = self.adjusted

        nlags = self.nlags
        if nlags is None:
            nobs = len(X)
            nlags = min(10 * np.log10(nobs), nobs - 1)
            nlags = int(nlags)

        candidate_sp = self.candidate_sp
        if candidate_sp is None:
            candidate_sp = range(2, nlags + 1)
        elif isinstance(candidate_sp, int):
            candidate_sp = [candidate_sp]

        fft = self.fft
        missing = self.missing

        acf_series, confint = acf(
            x=X,
            adjusted=adjusted,
            nlags=nlags,
            fft=fft,
            missing=missing,
            alpha=p_threshold,
        )
        self.acf_ = acf_series
        self.confint_ = confint
        lower = confint[:, 0]
        reject = lower < 0

        lower_cand = lower[candidate_sp]
        reject_cand = reject[candidate_sp]

        sorting = np.argsort(-lower_cand)
        reject_ordered = reject_cand[sorting]
        sp_ordered = np.array(candidate_sp)[sorting]
        sp_significant = sp_ordered[~reject_ordered]

        if len(sp_significant) > 0:
            self.sp_ = sp_significant[0]
            self.sp_significant_ = sp_significant
        else:
            self.sp_ = 1
            self.sp_significant_ = []

        return self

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
        params1 = {}
        params2 = {"candidate_sp": [3, 7, 12]}
        params3 = {"candidate_sp": 12}

        return [params1, params2, params3]


class SeasonalityACFqstat(BaseParamFitter):
    """Find candidate seasonality parameter using autocorrelation function LB q-stat.

    Uses ``statsmodels.tsa.stattools.act`` for computing the autocorrelation function,
    and uses its testing functionality to determine candidate seasonality parameters.
    ("seasonality parameter" are integer lags, and abbreviated by sp, below)

    Obtains Ljung-Box q-statistic to test for candidate sp at ``candidate_sp``.

    Then applies ``statsmodels.stats.multitest.multipletests`` to correct multiple
    tests.
    Fitted attributes returned are significant sp and the most significant sp.
    These can be used in conditional or unconditional deseasonalization.

    Note: this should be applied to stationary series.
        Quick stationarity transformation can be achieved by differencing.
        See also: Differencer

    Parameters
    ----------
    candidate_sp : None, int or list of int, optional, default = None
        candidate sp to test, and to restrict tests to; ints must be 2 or larger
        if None, will test all integer lags between 2 and ``nlags`` (inclusive)
    p_threshold : float, optional, default=0.05
        significance threshold to apply in testing for seasonality
    p_adjust : str, optional, default="fdr_by" (Benjamini/Yekutieli)
        multiple testing correction applied to p-values of candidate sp in acf test
        multiple testing correction is applied to Ljung-Box tests on candidate_sp
        values can be "none" or strings accepted by ``statsmodels`` ``multipletests``
        "none" = no multiple testim correction is applied, raw p-values are used
        "fdr_by" = Benjamini-Yekutieli FDR control procedure
        for other possible strings, see ``statsmodels.stats.multitest.multipletests``
    adjusted : bool, optional, default=False
        If True, then denominators for autocovariance are n-k, otherwise n.
    nlags : int, optional, default=None
        Number of lags to compute autocorrelations for and select from.
        At default None, uses ``min(10 * np.log10(nobs), nobs - 1)``.
        Will be ignored if ``candidate_sp`` is provided.
    fft : bool, optional, default=True
        If True, computes the ACF via FFT.
    missing : str, ["none", "raise", "conservative", "drop"], optional, default="none"
        Specifies how NaNs are to be treated.
        "none" performs no checks.
        "raise" raises an exception if NaN values are found.
        "drop" removes the missing observations and treats non-missing as contiguous.
        "conservative" computes the autocovariance using nan-ops so that nans are
            removed when computing the mean and cross-products that are used to
            estimate the autocovariance. When using "conservative",
            n is set to the number of non-missing observations.

    Attributes
    ----------
    sp_ : int, seasonality period at lowest p-level, if any sub-threshold, else 1
        if ``candidate_sp`` is passed, will be in ``candidate_sp`` or 1
    sp_significant_ : list of int, seasonality periods with sub-threshold p-levels
        ordered increasingly by p-level. Empty list, not [1], if none are sub-threshold

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.param_est.seasonality import SeasonalityACFqstat
    >>> X = load_airline().diff()[1:]
    >>> sp_est = SeasonalityACFqstat(candidate_sp=[3, 7, 12])  # doctest: +SKIP
    >>> sp_est.fit(X)  # doctest: +SKIP
    SeasonalityACFqstat(...)
    >>> sp_est.get_fitted_params()["sp_significant"]  # doctest: +SKIP
    array([12,  7,  3])
    """

    _tags = {
        "authors": "fkiraly",
        "X_inner_mtype": "pd.Series",  # which types do _fit/_predict, support for X?
        "scitype:X": "Series",  # which X scitypes are supported natively?
        "capability:missing_values": True,  # can estimator handle missing data?
        "capability:multivariate": False,  # can estimator handle multivariate data?
        "python_dependencies": "statsmodels",
    }

    def __init__(
        self,
        candidate_sp=None,
        p_threshold=0.05,
        p_adjust="fdr_by",
        adjusted=False,
        nlags=None,
        fft=True,
        missing="none",
    ):
        self.candidate_sp = candidate_sp
        self.p_threshold = p_threshold
        self.p_adjust = p_adjust
        self.adjusted = adjusted
        self.nlags = nlags
        self.fft = fft
        self.missing = missing
        super().__init__()

    def _fit(self, X):
        """Fit estimator and estimate parameters.

        private _fit containing the core logic, called from fit

        Writes to self:
            Sets fitted model attributes ending in "_".

        Parameters
        ----------
        X : guaranteed to be of a type in self.get_tag("X_inner_mtype")
            Time series to which to fit the estimator.

        Returns
        -------
        self : reference to self
        """
        from statsmodels.stats.multitest import multipletests
        from statsmodels.tsa.stattools import acf

        p_threshold = self.p_threshold
        p_adjust = self.p_adjust
        adjusted = self.adjusted

        p_threshold = self.p_threshold
        adjusted = self.adjusted

        nlags = self.nlags
        if nlags is None:
            nobs = len(X)
            nlags = min(10 * np.log10(nobs), nobs - 1)
            nlags = int(nlags)

        candidate_sp = self.candidate_sp
        if candidate_sp is None:
            candidate_sp = range(2, nlags + 1)
        elif isinstance(candidate_sp, int):
            candidate_sp = [candidate_sp]

        fft = self.fft
        missing = self.missing

        acf_series, confint, qstat, pvalues = acf(
            x=X,
            adjusted=adjusted,
            nlags=nlags,
            fft=fft,
            missing=missing,
            alpha=p_threshold,
            qstat=True,
        )
        self.acf_ = acf_series
        self.confint_ = confint
        self.qstat_ = qstat
        self.pvalues_ = pvalues

        if candidate_sp is not None:
            if isinstance(candidate_sp, int):
                candidate_sp = [candidate_sp]
            csp_ixer = [c - 1 for c in candidate_sp]
            qstat_cand = qstat[csp_ixer]
            pvalues_cand = pvalues[csp_ixer]
        else:
            qstat_cand = qstat
            pvalues_cand = pvalues
            candidate_sp = range(2, nlags + 1)

        self.qstat_cand_ = qstat_cand
        self.pvalues_cand_ = pvalues_cand

        if p_adjust != "none":
            reject_cand, pvals_adj, _, _ = multipletests(
                pvals=pvalues_cand, alpha=p_threshold, method=p_adjust
            )
            self.pvalues_adjusted_ = pvals_adj
        else:
            self.pvalues_adjusted_ = pvalues_cand
            reject_cand = pvalues_cand > p_threshold

        sorting = np.argsort(pvalues_cand)
        reject_ordered = reject_cand[sorting]
        sp_ordered = np.array(candidate_sp)[sorting]
        sp_significant = sp_ordered[reject_ordered]

        if len(sp_significant) > 0:
            self.sp_ = sp_significant[0]
            self.sp_significant_ = sp_significant
        else:
            self.sp_ = 1
            self.sp_significant_ = []

        return self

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
        params1 = {}
        params2 = {"candidate_sp": [3, 7, 12]}
        params3 = {"candidate_sp": 12}

        return [params1, params2, params3]


class SeasonalityCanovaHansen(BaseParamFitter):
    r"""Estimate seasonal differencing order using the Canova-Hansen test.

    The Canova-Hansen seasonal stability test assesses the null hypothesis of
    deterministic, stable seasonality at a supplied seasonal period ``sp``.
    This estimator converts the test outcome into a seasonal differencing order
    ``D``: if the test statistic exceeds the Canova-Hansen critical value for
    ``sp``, the fitted ``D`` is 1, otherwise 0.

    The test is joint over all seasonal frequencies, at the 5% level, and the
    regression has a constant and no trend. As in [1]_, the series should have no
    trend or unit root at frequency zero: take first differences of such a series
    before fitting.

    This is useful when plugging fitted parameters into downstream seasonal
    forecasters such as ARIMA variants that expose ``sp`` and ``D``.

    Parameters
    ----------
    sp : int, optional, default=12
        Seasonal period to test. Must be an integer greater than 1.

    Attributes
    ----------
    sp_ : int
        Seasonal period tested.
    D_ : int
        Seasonal differencing order implied by the test. Takes values 0 or 1.
    test_statistic_ : float
        Canova-Hansen seasonal stability test statistic. NaN if it cannot be
        computed, in which case ``D_`` is 0.
    critical_value_ : float
        Critical value used for the supplied ``sp``.
    seasonal_unit_root_ : bool
        Whether a seasonal unit root is detected, i.e., whether ``D_ == 1``.

    References
    ----------
    .. [1] Canova, F., & Hansen, B. E. (1995). Are seasonal patterns constant
       over time? A test for seasonal stability. Journal of Business &
       Economic Statistics, 13(3), 237-252.

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.param_est.seasonality import SeasonalityCanovaHansen
    >>>
    >>> X = load_airline().diff()[1:]  # doctest: +SKIP
    >>> sp_est = SeasonalityCanovaHansen(sp=12)  # doctest: +SKIP
    >>> sp_est.fit(X)  # doctest: +SKIP
    SeasonalityCanovaHansen(...)
    >>> sp_est.get_fitted_params()["D"]  # doctest: +SKIP
    0
    """

    _tags = {
        "authors": "hass-nation",
        "X_inner_mtype": "pd.Series",
        "scitype:X": "Series",
        "capability:missing_values": False,
        "capability:multivariate": False,
    }

    # simulated 5% critical values for sp = 2, ..., 12, and the approximation for other
    # sp in _calc_critical_value, as in pmdarima (MIT) and the R package forecast
    _CH_CRIT_VALS = (
        0.4617146,
        0.7479655,
        1.0007818,
        1.2375350,
        1.4625240,
        1.6920200,
        1.9043096,
        2.1169602,
        2.3268562,
        2.5406922,
        2.7391007,
    )

    def __init__(self, sp=12):
        self.sp = sp
        super().__init__()

    def __post_init__(self):
        """Check that the seasonal period is valid."""
        if not isinstance(self.sp, (int, np.integer)) or self.sp < 2:
            raise ValueError("sp must be an integer greater than 1")

    @staticmethod
    def _seasonal_design_matrix(n_obs, sp):
        """Construct the ``sp - 1`` seasonal Fourier regressors used by the CH test.

        The columns are ``cos`` and ``sin`` at the frequencies ``i / sp`` for
        ``i = 1, ..., sp // 2``. For even ``sp``, the last ``sin`` is zero everywhere
        and is left out.
        """
        t = np.arange(n_obs) + 1
        n_frequencies = sp // 2
        fmat = np.empty((n_obs, 2 * n_frequencies), dtype=float)

        for i in range(1, n_frequencies + 1):
            fmat[:, 2 * i - 2] = np.cos(2 * np.pi * i * t / sp)
            fmat[:, 2 * i - 1] = np.sin(2 * np.pi * i * t / sp)

        return fmat[:, : sp - 1]

    @classmethod
    def _calc_critical_value(cls, sp):
        """Return the 5% critical value of the joint test at all frequencies.

        The null distribution is generalized von Mises with ``sp - 1`` degrees of
        freedom, one for each seasonal regressor.
        """
        if sp <= 12:
            return cls._CH_CRIT_VALS[sp - 2]
        if sp == 24:
            return 5.098624
        if sp == 52:
            return 10.341416
        if sp == 365:
            return 65.44445
        return 0.269 * (sp**0.928)

    @classmethod
    def _compute_test_statistic(cls, x, sp):
        """Compute the Canova-Hansen seasonal stability test statistic.

        This is ``trace(inv(omega) @ sum_t F_t F_t') / n_obs**2``, the joint test of
        [1]_ at all seasonal frequencies. ``F_t`` are the partial sums of the seasonal
        regressors times the OLS residuals, and ``omega`` is the Bartlett kernel
        estimate of their long-run covariance matrix.

        Returns NaN if ``omega`` is singular.
        """
        n_obs = x.shape[0]
        # the statistic does not depend on the location and scale of the series
        x = x - x.mean()
        x_max = np.abs(x).max()
        if x_max == 0:
            return 0.0
        x = x / x_max

        seasonal_terms = cls._seasonal_design_matrix(n_obs, sp)
        design = np.column_stack([np.ones(n_obs, dtype=float), seasonal_terms])
        coeffs, *_ = np.linalg.lstsq(design, x, rcond=None)
        residuals = x - design @ coeffs

        # residuals at rounding level: the seasonal pattern is exactly constant
        if np.abs(residuals).max() <= n_obs * np.finfo(float).eps:
            return 0.0
        residuals = residuals / residuals.std()

        scores = seasonal_terms * residuals[:, None]
        partial_sums = scores.cumsum(axis=0)

        truncation_lag = int(np.round(sp * ((n_obs / 100.0) ** 0.25)))
        omega = scores.T @ scores
        for lag in range(1, truncation_lag + 1):
            weight = 1 - lag / (truncation_lag + 1)
            autocovariance = scores[lag:].T @ scores[:-lag]
            omega += weight * (autocovariance + autocovariance.T)
        omega /= n_obs

        if np.linalg.matrix_rank(omega, hermitian=True) < sp - 1:
            return np.nan

        return np.trace(np.linalg.solve(omega, partial_sums.T @ partial_sums)) / (
            n_obs**2
        )

    def _fit(self, X):
        """Fit estimator and estimate parameters."""
        x = np.asarray(X, dtype=float)
        if np.isnan(x).any():
            raise ValueError(
                "SeasonalityCanovaHansen does not support missing values in X"
            )

        sp = int(self.sp)
        self.sp_ = sp
        self.nobs_ = x.shape[0]
        self.critical_value_ = self._calc_critical_value(sp)

        if self.nobs_ < 2 * sp + 5:
            self.test_statistic_ = np.nan
            reason = f"it needs at least {2 * sp + 5} observations, got {self.nobs_}"
        else:
            self.test_statistic_ = self._compute_test_statistic(x=x, sp=sp)
            reason = "the long-run covariance matrix is singular"

        if np.isnan(self.test_statistic_):
            warn(
                f"The Canova-Hansen test with sp={sp} cannot be computed, because "
                f"{reason}. The fitted parameter D is set to 0.",
                obj=self,
                stacklevel=2,
            )

        self.D_ = int(self.test_statistic_ > self.critical_value_)
        self.seasonal_unit_root_ = bool(self.D_)

        return self

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {}
        params2 = {"sp": 4}

        return [params1, params2]


class SeasonalityPeriodogram(BaseParamFitter):
    """Score periodicities by their spectral power.

    Computes seasonality periodogram based on ``iloc`` indices (not ``loc`` labels),
    and finds significant periods based on their spectral power, using
    Welch's method of periodogram averaging [1]_.

    Computes significant periods based on a threshold of the maximum power,
    i.e., periods with power above ``thresh * maxpower`` are considered significant,
    and the one with highest power is considered the main seasonality period.

    Significance is determined by thresholding as above, not by statistical testing.

    Based on ``seasonal`` package by ``welch`` [2]_.

    Parameters
    ----------
    min_period : int
        Disregard periods shorter than this number of samples.
        Defaults to 4
    max_period : int
        Disregard periods longer than this number of samples.
        Defaults to None
    thresh : float (0..1)
        Retain periods scoring above thresh*maxscore. Defaults to 0.10

    Attributes
    ----------
    sp_ : int, seasonality period with highest power, if any sub-threshold, else 1
    sp_significant_ : list of int, array of Fourier periods in descending order
        of their powers.

    References
    ----------
    .. [1]: https://en.wikipedia.org/wiki/Welch%27s_method
    .. [2]: https://github.com/welch/seasonal

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.param_est.seasonality import SeasonalityPeriodogram
    >>> X = load_airline().diff()[1:]
    >>> sp_est = SeasonalityPeriodogram()
    >>> sp_est.fit(X)
    SeasonalityPeriodogram(...)
    >>> sp_est.get_fitted_params()["sp"]
    6
    >>> sp_est.get_fitted_params()["sp_significant"]
    array([ 6, 12, 14,  4, 10,  5])
    """

    _tags = {
        "authors": ["welch", "blazingbhavneek", "JATAYU000"],
        "maintainers": ["blazingbhavneek"],
        "X_inner_mtype": "pd.Series",
        "scitype:X": "Series",
        "capability:missing_values": True,
        "capability:multivariate": False,
    }

    def __init__(self, min_period=4, max_period=None, thresh=0.10):
        self.min_period = min_period
        self.max_period = max_period
        self.thresh = thresh
        self.MIN_FFT_CYCLES = 3.0
        self.MAX_FFT_PERIOD = 512
        super().__init__()

    def periodogram_peaks(self, data, min_period=4, max_period=None, thresh=0.90):
        """Return a list of intervals containg high-scoring periods.

        Use a robust periodogram to estimate ranges containing
        high-scoring periodicities in possibly short, noisy data. Returns
        each peak period along with its adjacent bracketing periods from
        the FFT coefficient sequence.

        Data should be detrended for sharpest results, but trended data
        can be accommodated by lowering thresh (resulting in more
        intervals being returned)

        Code adapted from the standalone ``seasonal`` package by ``welch``.

        Parameters
        ----------
        data : 1D ndarray
            Data series, evenly spaced samples.
        min_period : int, optional, default=4
            Disregard periods shorter than this number of samples.
        max_period : int, optional, default = None = as below
            Disregard periods longer than this number of samples.
            Defaults to the smaller of len(data)/MIN_FFT_CYCLES or MAX_FFT_PERIOD
        thresh : float (0..1), optional, default=0.9
            Retain periods scoring above thresh*maxscore.

        Returns
        -------
        periods : array of quads, or None
            Array of (period, power, period-, period+), maximizing period
            and its score, and FFT periods bracketing the maximizing
            period, returned in decreasing order of score

        Notes
        -----
        This method is adapted from the standalone seasonal package.

        References
        ----------
        .. [1] https://github.com/welch/seasonal
        """
        periods, power = self.periodogram(data, min_period, max_period)
        if np.all(np.isclose(power, 0.0)):
            return None  # DC
        result = []
        keep = power.max() * thresh
        while True:
            peak_i = power.argmax()
            if power[peak_i] < keep:
                break
            min_period = periods[min(peak_i + 1, len(periods) - 1)]
            max_period = periods[max(peak_i - 1, 0)]
            result.append([periods[peak_i], power[peak_i], min_period, max_period])
            power[peak_i] = 0
        return result if len(result) else None

    def periodogram(self, data, min_period=4, max_period=None):
        """Score periodicities by their spectral power.

        Produce a robust periodogram estimate for each possible periodicity
        of the (possibly noisy) data.

        Code adapted from the standalone ``seasonal`` package by ``welch``.

        Parameters
        ----------
        data : 1D ndarray
            Data series, having at least three periods of data.
        min_period : int, optional, default=4
            Disregard periods shorter than this number of samples.
        max_period : int, optional, default = None = as below
            Disregard periods longer than this number of samples.
            Defaults to the smaller of len(data)/MIN_FFT_CYCLES or MAX_FFT_PERIOD

        Returns
        -------
        periods, power : ndarray, ndarray
            Periods is an array of Fourier periods in descending order,
            beginning with the first one greater than max_period.
            Power is an array of spectral power values for the periods

        Notes
        -----
        This uses Welch's method (no relation) of periodogram
        averaging[1]_, which trades off frequency precision for better
        noise resistance. We don't look for sharp period estimates from
        it, as it uses the FFT, which evaluates at periods N, N/2, N/3, ...,
        so that longer periods are sparsely sampled.

        References
        ----------
        .. [1]: https://en.wikipedia.org/wiki/Welch%27s_method
        .. [2]: https://github.com/welch/seasonal
        """
        import scipy.signal

        data = np.asarray(data)
        if max_period is None:
            max_period = int(min(len(data) / self.MIN_FFT_CYCLES, self.MAX_FFT_PERIOD))
        nperseg = min(max_period * 2, len(data) // 2)  # FFT window
        freqs, power = scipy.signal.welch(
            data, 1.0, scaling="spectrum", nperseg=nperseg
        )
        periods = np.array([int(round(1.0 / freq)) for freq in freqs[1:]])
        power = power[1:]
        # take the max among frequencies having the same integer part
        idx = 1
        while idx < len(periods):
            if periods[idx] == periods[idx - 1]:
                power[idx - 1] = max(power[idx - 1], power[idx])
                periods, power = np.delete(periods, idx), np.delete(power, idx)
            else:
                idx += 1
        power[periods == nperseg] = 0  # disregard the artifact at nperseg
        min_i = len(periods[periods >= max_period]) - 1
        max_i = len(periods[periods < min_period])
        periods, power = periods[min_i:-max_i], power[min_i:-max_i]
        return periods, power

    def _fit(self, X):
        """Fit estimator and estimate parameters.

        private _fit containing the core logic, called from fit

        Writes to self:
            Sets fitted model attributes ending in "_".

        Parameters
        ----------
        X : guaranteed to be of a type in self.get_tag("X_inner_mtype")
            Time series to which to fit the estimator.

        Returns
        -------
        self : reference to self
        """
        seasons = self.periodogram_peaks(
            X,
            min_period=self.min_period,
            max_period=self.max_period,
            thresh=self.thresh,
        )

        if seasons is None or len(seasons) == 0:
            self.sp_ = 1
            self.sp_significant_ = []
        else:
            seasons = [int(x[0]) for x in seasons]
            self.sp_significant_ = np.array(seasons)
            self.sp_ = int(self.sp_significant_[0])

        return self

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
        params1 = {}
        params2 = {"min_period": 5, "max_period": 24, "thresh": 0.1}
        params3 = {"min_period": 5}

        return [params1, params2, params3]
