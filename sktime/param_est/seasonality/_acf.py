# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Parameter estimators for seasonality - autocorrelation function."""

__all__ = ["SeasonalityACF"]

import numpy as np

from sktime.param_est.base import BaseParamFitter


def _acf_with_candidates(X, candidate_sp, nlags, missing, **kwargs):
    """Compute the ACF through the largest lag needed by a seasonal test."""
    from statsmodels.tsa.stattools import acf

    from sktime.utils.adapters._safe_call import _method_has_arg
    from sktime.utils.validation import is_int

    if isinstance(missing, str):
        missing = missing.lower()
    if missing == "drop":
        X = X.dropna()
    nobs = X.count() if missing == "conservative" else len(X)
    if nobs < 2:
        raise ValueError("At least two observations are required to compute the ACF.")

    if candidate_sp is None:
        if nlags is None:
            nlags = int(10 * np.log10(nobs))
        if not is_int(nlags) or nlags < 1:
            raise ValueError("nlags must be a positive integer.")
        nlags = min(nlags, nobs - 1)
        candidates = np.arange(2, nlags + 1)
    else:
        if is_int(candidate_sp):
            candidate_sp = [candidate_sp]
        if np.ndim(candidate_sp) != 1 or any(
            not is_int(lag) or not 2 <= lag < nobs for lag in candidate_sp
        ):
            raise ValueError(
                f"candidate_sp must contain integer lags >= 2 and < {nobs} "
                "(the number of available observations)."
            )
        candidates = np.asarray(candidate_sp, dtype=int)
        nlags = max(candidates, default=1)

    # For a constant series the variance is zero. Even tiny centering errors
    # can otherwise produce apparently significant autocorrelations.
    if X.nunique() < 2 and not (missing == "raise" and X.hasnans):
        return candidates, (
            np.full(nlags + 1, np.nan),
            np.full((nlags + 1, 2), np.nan),
            np.full(nlags, np.nan),
            np.full(nlags, np.nan),
        )

    # statsmodels 0.15 introduced a fixed-length result for all ACF calls.
    if _method_has_arg(acf, "result_object"):
        kwargs["result_object"] = True
    return candidates, acf(X, nlags=nlags, missing=missing, **kwargs)


class SeasonalityACF(BaseParamFitter):
    """Find candidate seasonality parameter using autocorrelation function CI.

    Uses ``statsmodels.tsa.stattools.acf`` for computing the autocorrelation function,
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
        Test only these integer lags, each at least 2 and smaller than the
        available sample size. If None, test lags 2 through ``nlags`` inclusive.
    p_threshold : float, optional, default=0.05
        significance threshold to apply in testing for seasonality
    adjusted : bool, optional, default=False
        If True, then denominators for autocovariance are n-k, otherwise n.
    nlags : int, optional, default=None
        Number of lags to compute autocorrelations for and select from.
        At default None, uses ``min(10 * np.log10(nobs), nobs - 1)``.
        Capped at ``nobs - 1``, counting non-missing values for ``"drop"``
        and ``"conservative"``. Explicit candidates override this setting and
        the ACF is computed through the largest requested lag.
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
    sp_ : int
        Significant lag with the largest lower confidence limit, or 1 if none.
    sp_significant_ : array of int or empty list
        Significant lags in decreasing order of lower confidence limit.
        Undefined correlations, including those of constant series, are excluded.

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
        candidates, result = _acf_with_candidates(
            X,
            candidate_sp=self.candidate_sp,
            nlags=self.nlags,
            missing=self.missing,
            adjusted=self.adjusted,
            fft=self.fft,
            alpha=self.p_threshold,
        )
        self.acf_, self.confint_ = result[:2]
        lower = self.confint_[candidates, 0]
        order = np.argsort(-lower)
        significant = np.isfinite(lower) & (lower >= 0)
        sp_significant = candidates[order][significant[order]]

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
