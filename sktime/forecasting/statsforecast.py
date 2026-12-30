# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Interfaces to estimators from statsforecast by Nixtla."""

__author__ = ["AzulGarza", "yarnabrina"]

__all__ = [
    "StatsForecastAutoARIMA",
    "StatsForecastAutoCES",
    "StatsForecastAutoETS",
    "StatsForecastAutoTBATS",
    "StatsForecastAutoTheta",
    "StatsForecastMSTL",
    "StatsForecastADIDA",
    "StatsForecastSeasonalExponentialSmoothing",
]

import numpy as np
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.forecasting.base import BaseForecaster, ForecastingHorizon
from sktime.forecasting.base.adapters._generalised_statsforecast import (
    StatsForecastBackAdapter,
    _GeneralisedStatsForecastAdapter,
)


class StatsForecastAutoARIMA(_GeneralisedStatsForecastAdapter):
    """StatsForecast AutoARIMA estimator.

    Direct interface to ``statsforecast.models.AutoARIMA`` by Nixtla.

    This estimator directly interfaces ``AutoARIMA``,
    from ``statsforecast`` [2]_ by Nixtla.
    The ``statsforecast`` implementation is inspired
    by Hyndman's forecast::auto.arima [1]_.

    Returns best ARIMA model according to either AIC, AICc or BIC value.
    The function conducts a search over possible model within
    the order constraints provided.

    Parameters
    ----------
    start_p: int (default 2)
        Starting value of p in stepwise procedure.
    d: int optional (default None)
        Order of first-differencing.
        If missing, will choose a value based on ``test``.
    start_q: int (default 2)
        Starting value of q in stepwise procedure.
    max_p: int (default 5)
        Maximum value of p.
    max_d: int (default 2)
        Maximum number of non-seasonal differences
    max_q: int (default 5)
        Maximum value of q.
    start_P: int (default 1)
        Starting value of P in stepwise procedure.
    D: int optional (default None)
        Order of seasonal-differencing.
        If missing, will choose a value based on ``season_test``.
    start_Q: int (default 1)
        Starting value of Q in stepwise procedure.
    max_P: int (default 2)
        Maximum value of P.
    max_D: int (default 1)
        Maximum number of seasonal differences
    max_Q: int (default 2)
        Maximum value of Q.
    max_order: int (default 5)
        Maximum value of p+q+P+Q if model selection is not stepwise.
    sp: int (default 1)
        Number of observations per unit of time.
        For example 24 for Hourly data.
    seasonal: bool (default True)
        If False, restricts search to non-seasonal models.
    stationary: bool (default False)
        If True, restricts search to stationary models.
    information_criterion: str (default 'aicc')
        Information criterion to be used in model selection.
        It can be chosen from among the following strings:
        - 'aicc' for Akaike's information criterion corrected.
        - 'aic' for Akaike's information criterion.
        - 'bic' for bayesian information criterion.
    test: str (default 'kpss')
        Type of unit root test to use. See ndiffs for details.
        Only 'kpss' for the Kwiatkowski-Phillip-Schmidt-Shin test
        is allowed.
    seasonal_test: str (default 'seas')
        This determines which method is used to select the number
        of seasonal differences.
        The default method ('seas') is to use a measure of seasonal
        strength computed from an STL decomposition.
        Other possibilities involve seasonal unit root tests.
        Only 'seas' is allowed.
    stepwise: bool (default True)
        If True, will do stepwise selection (faster).
        Otherwise, it searches over all models.
        Non-stepwise selection can be very slow,
        especially for seasonal models.
    n_jobs: int (default 2)
        Allows the user to specify the amount of parallel processes to be used
        if parallel = True and stepwise = False.
        If None, then the number of logical cores is
        automatically detected and all available cores are used.
    trend: bool (default True)
        If True, models with drift terms are considered.
    method: str optional (default None)
        fitting method: maximum likelihood or minimize conditional
        sum-of-squares.
        The default (unless there are missing values)
        is to use conditional-sum-of-squares to find starting values,
        then maximum likelihood. Can be abbreviated.
        It can be chosen from among the following strings:

        - 'CSS-ML' for conditional sum-of-squares to find starting values and
          then maximum likelihood.
        - 'ML' for maximum likelihood.
        - 'CSS' for conditional sum-of-squares.

    offset_test_args: dict optional (default None)
        Additional arguments to be passed to the unit root test.
    seasonal_test_args: dict optional (default None)
        Additional arguments to be passed to the seasonal
        unit root test. See nsdiffs for details.
    trace: bool (default False)
        If True, the list of ARIMA models considered will be reported.
    n_fits: int (default 94)
        Maximum number of models considered in the stepwise search.
    with_intercept: bool (default True)
        If True, models with a non-zero mean are considered.
    approximation: bool optional (default None)
        If True, estimation is via conditional sums of squares
        and the information criteria used for model
        selection are approximated.
        The final model is still computed using
        maximum likelihood estimation.
        Approximation should be used for long time series
        or a high seasonal period to avoid excessive computation times.
    truncate: bool optional (default None)
        An integer value indicating how many observations
        to use in model selection.
        The last truncate values of the series are
        used to select a model when truncate is not None
        and approximation=True.
        All observations are used if either truncate=None
        or approximation=False.
    blambda: float optional (default None)
        Box-Cox transformation parameter.
        If lambda="auto", then a transformation is automatically
        selected using BoxCox.lambda.
        The transformation is ignored if None.
        Otherwise, data transformed before model is estimated.
    biasadj: bool (default False)
        Use adjusted back-transformed mean for Box-Cox transformations.
        If transformed data is used to produce forecasts and fitted values,
        a regular back transformation will result in median forecasts.
        If biasadj is True, an adjustment will be made to produce
        mean forecasts and fitted values.
    parallel: bool (default False)
        If True and stepwise = False, then the specification search
        is done in parallel.
        This can give a significant speedup on multicore machines.

    References
    ----------
    .. [1] https://github.com/robjhyndman/forecast
    .. [2] https://github.com/Nixtla/statsforecast

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.statsforecast import StatsForecastAutoARIMA
    >>> y = load_airline()
    >>> forecaster = StatsForecastAutoARIMA(  # doctest: +SKIP
    ...     sp=12, d=0, max_p=2, max_q=2
    ... )
    >>> forecaster.fit(y)  # doctest: +SKIP
    StatsForecastAutoARIMA(...)
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["AzulGarza", "yarnabrina"],
        "maintainers": ["AzulGarza"],
        # "python_dependencies": "statsforecast"
        # inherited from _GeneralisedStatsForecastAdapter
        # estimator type
        # --------------
        "category": ["statistical"],
        "capability:exogenous": True,
        "capability:pred_int": True,
        "capability:pred_int:insample": True,
        "python_dependencies": ["statsforecast>=1.0.0"],
        "capability:non_contiguous_X": False,
        # CI and test flags
        # -----------------
        "tests:core": True,  # should tests be triggered by framework changes?
    }

    def __init__(
        self,
        start_p: int = 2,
        d: int | None = None,
        start_q: int = 2,
        max_p: int = 5,
        max_d: int = 2,
        max_q: int = 5,
        start_P: int = 1,
        D: int | None = None,
        start_Q: int = 1,
        max_P: int = 2,
        max_D: int = 1,
        max_Q: int = 2,
        max_order: int = 5,
        sp: int = 1,
        seasonal: bool = True,
        stationary: bool = False,
        information_criterion: str = "aicc",
        test: str = "kpss",
        seasonal_test: str = "seas",
        stepwise: bool = True,
        n_jobs: int = 2,
        trend: bool = True,
        method: str | None = None,
        offset_test_args: str | None = None,
        seasonal_test_args: dict | None = None,
        trace: bool = False,
        n_fits: int = 94,
        with_intercept: bool = True,
        approximation: bool | None = None,
        truncate: bool | None = None,
        blambda: float | None = None,
        biasadj: bool = False,
        parallel: bool = False,
    ):
        self.start_p = start_p
        self.d = d
        self.start_q = start_q
        self.max_p = max_p
        self.max_d = max_d
        self.max_q = max_q
        self.start_P = start_P
        self.D = D
        self.start_Q = start_Q
        self.max_P = max_P
        self.max_D = max_D
        self.max_Q = max_Q
        self.max_order = max_order
        self.sp = sp
        self.seasonal = seasonal
        self.stationary = stationary
        self.information_criterion = information_criterion
        self.test = test
        self.seasonal_test = seasonal_test
        self.stepwise = stepwise
        self.n_jobs = n_jobs
        self.trend = trend
        self.method = method
        self.offset_test_args = offset_test_args
        self.seasonal_test_args = seasonal_test_args
        self.trace = trace
        self.n_fits = n_fits
        self.with_intercept = with_intercept
        self.approximation = approximation
        self.truncate = truncate
        self.blambda = blambda
        self.biasadj = biasadj
        self.parallel = parallel

        super().__init__()

    def _get_statsforecast_class(self):
        """Get the class of the statsforecast forecaster."""
        from statsforecast.models import AutoARIMA

        return AutoARIMA

    def _get_statsforecast_params(self):
        return {
            "d": self.d,
            "D": self.D,
            "max_p": self.max_p,
            "max_q": self.max_q,
            "max_P": self.max_P,
            "max_Q": self.max_Q,
            "max_order": self.max_order,
            "max_d": self.max_d,
            "max_D": self.max_D,
            "start_p": self.start_p,
            "start_q": self.start_q,
            "start_P": self.start_P,
            "start_Q": self.start_Q,
            "stationary": self.stationary,
            "seasonal": self.seasonal,
            "ic": self.information_criterion,
            "stepwise": self.stepwise,
            "nmodels": self.n_fits,
            "trace": self.trace,
            "approximation": self.approximation,
            "method": self.method,
            "truncate": self.truncate,
            "test": self.test,
            "test_kwargs": self.offset_test_args,
            "seasonal_test": self.seasonal_test,
            "seasonal_test_kwargs": self.seasonal_test_args,
            "allowdrift": self.trend,
            "allowmean": self.with_intercept,
            "blambda": self.blambda,
            "biasadj": self.biasadj,
            "parallel": self.parallel,
            "num_cores": self.n_jobs,
            "season_length": self.sp,
        }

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
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        del parameter_set  # to avoid being detected as unused by ``vulture`` etc.

        params = [{}, {"approximation": True, "max_p": 4, "max_Q": 1}]

        return params


class StatsForecastAutoTheta(_GeneralisedStatsForecastAdapter):
    """Statsforecast AutoTheta estimator.

    Direct interface to ``statsforecast.models.AutoTheta`` by Nixtla.

    This estimator directly interfaces ``AutoTheta``,
    from ``statsforecast`` [1]_ by Nixtla.

    AutoTheta model automatically selects the best Theta (Standard Theta Model ("STM"),
    Optimized Theta Model ("OTM"), Dynamic Standard Theta Model ("DSTM"), Dynamic
    Optimized Theta Model ("DOTM")) model using mse.

    Parameters
    ----------
    season_length : int, optional, default=1
        number of observations per unit of time (e.g. 24 for hourly data), by default 1

    decomposition_type : str, optional, default="multiplicative"
        possible values: "additive", "multiplicative"
        type of seasonal decomposition, by default "multiplicative"

    model : Optional[str], optional
        controlling Theta Model, by default searches the best model
        possible values: "STM", "OTM", "DSTM", "DOTM"

    References
    ----------
    .. [1] https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#autotheta

    See Also
    --------
    ThetaForecaster

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.statsforecast import StatsForecastAutoTheta
    >>> y = load_airline()
    >>> forecaster = StatsForecastAutoTheta(  # doctest: +SKIP
    ...     season_length=12, decomposition_type="additive", model="OTM"
    ... )
    >>> forecaster.fit(y)  # doctest: +SKIP
    StatsForecastAutoTheta(...)
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": [
            "AzulGarza",
            "jmoralez",
            "yarnabrina",
            "arnaujc91",
            "luca-miniati",
        ],
        # AzulGarza, jmoralez for statsforecast theta
        # "maintainers": ["yarnabrina"],
        # "python_dependencies": "statsforecast"
        # inherited from _GeneralisedStatsForecastAdapter
        # estimator type
        # --------------
        "category": ["statistical"],
        "capability:exogenous": False,
        "capability:pred_int": True,
        "capability:pred_int:insample": True,
        "python_dependencies": ["statsforecast>=1.3.0"],
    }

    def __init__(
        self,
        season_length: int = 1,
        decomposition_type: str = "multiplicative",
        model: str | None = None,
    ):
        self.season_length = season_length
        self.decomposition_type = decomposition_type
        self.model = model

        super().__init__()

    def _get_statsforecast_class(self):
        """Get the class of the statsforecast forecaster."""
        from statsforecast.models import AutoTheta

        return AutoTheta

    def _get_statsforecast_params(self):
        return {
            "season_length": self.season_length,
            "decomposition_type": self.decomposition_type,
            "model": self.model,
        }

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.
            There are currently no reserved values for forecasters.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        del parameter_set  # to avoid being detected as unused by ``vulture`` etc.

        params = [{}, {"season_length": 4}]

        return params


class StatsForecastAutoETS(_GeneralisedStatsForecastAdapter):
    """StatsForecast Automatic Exponential Smoothing model.

    Direct interface to ``statsforecast.models.AutoETS``,
    from ``statsforecast`` [1]_ by Nixtla.
    The ``statsforecast`` implementation is a mirror of Hyndman's forecast::ets [2]_.

    Automatically selects the best ETS (Error, Trend, Seasonality) model using an
    information criterion. Default is Akaike Information Criterion (AICc), while
    particular models are estimated using maximum likelihood. The state-space
    equations can be determined based on their $M$ multiplicative, $A$ additive, $Z$
    optimized or $N$ omitted components. The ``model`` string parameter defines the ETS
    equations: E in [$M, A, Z$], T in [$N, A, M, Z$], and S in [$N, A, M, Z$].

    For example when model='ANN' (additive error, no trend, and no seasonality), ETS
    will explore only a simple exponential smoothing.

    If the component is selected as 'Z', it operates as a placeholder to ask the
    AutoETS model to figure out the best parameter.

    Parameters
    ----------
    season_length : int, optional (default=1)
        Number of observations per unit of time. Ex: 24 Hourly data.
    model : str, optional (default="ZZZ")
        Controlling state-space-equations.
    damped : bool, optional (default=None)
        A parameter that 'dampens' the trend.
    phi : float, optional (default=None)
        Smoothing parameter for trend damping. Only used when ``damped=True``.

    References
    ----------
    .. [1] https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#autoets
    .. [2] https://github.com/robjhyndman/forecast

    See Also
    --------
    AutoETS

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.statsforecast import StatsForecastAutoETS
    >>> y = load_airline()
    >>> forecaster = StatsForecastAutoETS(  # doctest: +SKIP
    ...     season_length=12, model="AAN", damped=True
    ... )
    >>> forecaster.fit(y)  # doctest: +SKIP
    StatsForecastAutoETS(...)
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": [
            "AzulGarza",
            "jmoralez",
            "yarnabrina",
            "arnaujc91",
            "luca-miniati",
        ],
        # AzulGarza and jmoralez for statsforecast AutoETS
        "maintainers": ["yarnabrina"],
        "python_dependencies": ["statsforecast>=1.3.2"],
        # inherited from _GeneralisedStatsForecastAdapter
        # estimator type
        # --------------
        "category": ["statistical"],
        "capability:exogenous": False,
        "capability:pred_int": True,
        "capability:pred_int:insample": True,
        "tests:skip_by_name": ["test_update_with_exogenous_variables"],
    }

    def __init__(
        self,
        season_length: int = 1,
        model: str = "ZZZ",
        damped: bool | None = None,
        phi: float | None = None,
    ):
        self.season_length = season_length
        self.model = model
        self.damped = damped
        self.phi = phi

        super().__init__()

    def _get_statsforecast_class(self):
        """Create underlying forecaster instance."""
        from statsforecast.models import AutoETS

        return AutoETS

    def _get_statsforecast_params(self):
        return {
            "season_length": self.season_length,
            "model": self.model,
            "damped": self.damped,
            "phi": self.phi,
        }

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.
            There are currently no reserved values for forecasters.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        del parameter_set  # to avoid being detected as unused by ``vulture`` etc.

        params = [{}, {"season_length": 4, "model": "ZMZ"}]

        return params


class StatsForecastAutoCES(_GeneralisedStatsForecastAdapter):
    """StatsForecast Complex Exponential Smoothing model.

    Direct interface to ``statsforecast.models.AutoCES``,
    from ``statsforecast`` [1]_ by Nixtla.

    Automatically selects the best Complex Exponential Smoothing model using an
    information criterion. Default is Akaike Information Criterion (AICc), while
    particular models are estimated using maximum likelihood. The state-space equations
    can be determined based on their $S$ simple, $P$ partial, $Z$ optimized or $N$
    omitted components. The ``model`` string parameter defines the kind of CES model:
    $N$ for simple CES (without seasonality), $S$ for simple seasonality (lagged CES),
    $P$ for partial seasonality (without complex part), $F$ for full seasonality
    (lagged CES with real and complex seasonal parts).

    If the component is selected as 'Z', it operates as a placeholder to ask the
    AutoCES model to figure out the best parameter.

    Parameters
    ----------
    season_length : int, optional (default=1)
        Number of observations per unit of time. Ex: 24 Hourly data.
    model : str, optional (default="Z")
        Controlling state-space-equations.

    References
    ----------
    .. [1] https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#autoces

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.statsforecast import StatsForecastAutoCES
    >>> y = load_airline()
    >>> forecaster = StatsForecastAutoCES(season_length=12)  # doctest: +SKIP
    >>> forecaster.fit(y)  # doctest: +SKIP
    StatsForecastAutoCES(...)
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": [
            "AzulGarza",
            "jmoralez",
            "MMenchero",
            "yarnabrina",
            "arnaujc91",
            "luca-miniati",
        ],
        # AzulGarza, jmoralez, MMenchero for statsforecast AutoCES
        # "maintainers": ["yarnabrina"],
        # "python_dependencies": "statsforecast"
        # inherited from _GeneralisedStatsForecastAdapter
        # estimator type
        # --------------
        "category": ["statistical"],
        "capability:exogenous": False,
        "capability:pred_int": True,
        "capability:pred_int:insample": True,
        "python_dependencies": ["statsforecast>=1.1.0"],
        "tests:specific": ["sktime.forecasting.tests.test_statsforecast"],
    }

    def __init__(self, season_length: int = 1, model: str = "Z"):
        self.season_length = season_length
        self.model = model

        super().__init__()

    def _get_statsforecast_class(self):
        """Get the class of the statsforecast forecaster."""
        from statsforecast.models import AutoCES

        return AutoCES

    def _get_statsforecast_params(self):
        return {
            "season_length": self.season_length,
            "model": self.model,
        }

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.
            There are currently no reserved values for forecasters.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        del parameter_set  # to avoid being detected as unused by ``vulture`` etc.

        params = [{}, {"season_length": 4, "model": "Z"}]

        return params


class StatsForecastAutoTBATS(_GeneralisedStatsForecastAdapter):
    """StatsForecast TBATS model.

    Direct interface to ``statsforecast.models.AutoTBATS``,
    from ``statsforecast`` [1]_ by Nixtla.

    Automatically selects the best TBATS model from all feasible combinations of the
    parameters ``use_boxcox``, ``use_trend``, ``use_damped_trend``, and
    ``use_arma_errors``.
    Selection is made using the AIC.

    Default value for ``use_arma_errors`` is ``True`` since this enables the evaluation
    of
    models with and without ARMA errors.

    Parameters
    ----------
    seasonal_periods : int or list of int. (default=1)
        Number of observations per unit of time. Ex: 24 Hourly data.
    use_boxcox : bool (default=None)
        Whether or not to use a Box-Cox transformation. By default tries both.
    use_trend : bool (default=None)
        Whether or not to use a trend component. By default tries both.
    use_damped_trend : bool (default=None)
        Whether or not to dampen the trend component. By default tries both.
    use_arma_errors : bool (default=True)
        Whether or not to use a ARMA errors.
        Default is True and this evaluates both models.
    bc_lower_bound : float (default=0.0)
        Lower bound for the Box-Cox transformation.
    bc_upper_bound : float (default=1.0)
        Upper bound for the Box-Cox transformation.

    See Also
    --------
    BATS
    TBATS

    References
    ----------
    .. [1] https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#autotbats

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.statsforecast import StatsForecastAutoTBATS
    >>> y = load_airline()
    >>> forecaster = StatsForecastAutoTBATS(  # doctest: +SKIP
    ...     seasonal_periods=12, use_trend=True, use_arma_errors=False
    ... )
    >>> forecaster.fit(y)  # doctest: +SKIP
    StatsForecastAutoTBATS(...)
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": [
            "MMenchero",
            "jmoralez",
            "yarnabrina",
            "arnaujc91",
            "luca-miniati",
        ],
        # MMenchero and jmoralez for statsforecast AutoTBATS
        # "maintainers": ["yarnabrina"],
        # "python_dependencies": "statsforecast"
        # inherited from _GeneralisedStatsForecastAdapter
        # estimator type
        # --------------
        "category": ["statistical"],
        "capability:exogenous": False,
        "capability:pred_int": True,
        "capability:pred_int:insample": True,
        "python_dependencies": ["statsforecast>=1.7.2"],
    }

    def __init__(
        self,
        seasonal_periods: int | list[int] = 1,
        use_boxcox: bool | None = None,
        use_trend: bool | None = None,
        use_damped_trend: bool | None = None,
        use_arma_errors: bool = True,
        bc_lower_bound: float = 0.0,
        bc_upper_bound: float = 1.0,
    ):
        self.seasonal_periods = seasonal_periods
        self.use_boxcox = use_boxcox
        self.use_trend = use_trend
        self.use_damped_trend = use_damped_trend
        self.use_arma_errors = use_arma_errors
        self.bc_lower_bound = bc_lower_bound
        self.bc_upper_bound = bc_upper_bound

        super().__init__()

    def _get_statsforecast_class(self):
        """Create underlying forecaster instance."""
        from statsforecast.models import AutoTBATS

        return AutoTBATS

    def _get_statsforecast_params(self) -> dict:
        return {
            "season_length": self.seasonal_periods,
            "use_boxcox": self.use_boxcox,
            "use_trend": self.use_trend,
            "use_damped_trend": self.use_damped_trend,
            "use_arma_errors": self.use_arma_errors,
            "bc_lower_bound": self.bc_lower_bound,
            "bc_upper_bound": self.bc_upper_bound,
        }

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.
            There are currently no reserved values for forecasters.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        del parameter_set  # to avoid being detected as unused by `vulture` etc.

        params = [
            {
                "seasonal_periods": 3,
                "use_boxcox": True,
                "bc_lower_bound": 0.25,
                "bc_upper_bound": 0.75,
            },
            {
                "seasonal_periods": [3, 12],
                "use_boxcox": False,
                "use_trend": True,
                "use_damped_trend": True,
                "use_arma_errors": False,
            },
        ]

        return params


class StatsForecastMSTL(_GeneralisedStatsForecastAdapter):
    """StatsForecast Multiple Seasonal-Trend decomposition using LOESS model.

    Direct interface to ``statsforecast.models.MSTL``,
    from ``statsforecast`` [1]_ by Nixtla, with a back-adapter that allows
    to use ``sktime`` forecasters as trend forecasters.

    The MSTL (Multiple Seasonal-Trend decomposition using LOESS) decomposes the time
    series in multiple seasonalities using LOESS. Then forecasts the trend using
    a custom non-seasonal model (``trend_forecaster``) and each seasonality using a
    SeasonalNaive model. MSTL requires the input time series data to be univariate.

    Parameters
    ----------
    season_length : Union[int, List[int]]
        Number of observations per unit of time. For multiple seasonalities use a
        list.
    trend_forecaster : estimator, optional, default=StatsForecastAutoETS()
        Sktime estimator used to make univariate forecasts. Multivariate estimators are
        not supported.
    stl_kwargs : dict, optional
        Extra arguments to pass to [``statsmodels.tsa.seasonal.STL``]

        (https://www.statsmodels.org/dev/generated/statsmodels.tsa.seasonal.STL.html#statsmodels.tsa.seasonal.STL).
        The ``period`` and ``seasonal`` arguments are reserved.
    pred_int_kwargs : dict, optional
        Extra arguments to pass to [``statsforecast.utils.ConformalIntervals``].

    References
    ----------
    .. [1]
        https://nixtla.github.io/statsforecast/src/core/models.html#mstl

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.statsforecast import StatsForecastMSTL

    >>> y = load_airline()
    >>> model = StatsForecastMSTL(season_length=[3,12]) # doctest: +SKIP
    >>> fitted_model = model.fit(y=y) # doctest: +SKIP
    >>> y_pred = fitted_model.predict(fh=3) # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": [
            "AzulGarza",
            "jmoralez",
            "luca-miniati",
            "yarnabrina",
            "arnaujc91",
        ],
        # AzulGarza and jmoralez for statsforecast MSTL
        "maintainers": "luca-miniati",
        # "python_dependencies": "statsforecast"
        # inherited from _GeneralisedStatsForecastAdapter
        # estimator type
        # --------------
        "category": ["statistical"],
        "capability:exogenous": False,
        "capability:pred_int": False,
        "capability:pred_int:insample": False,
        "python_dependencies": ["statsforecast>=1.2.0"],
        "tests:specific": ["sktime.forecasting.tests.test_statsforecast"],
        # CI and test flags
        # -----------------
        "tests:skip_by_name": [
            "test_update_with_exogenous_variables",
            "test_pred_int_tag",  # failing in probabilistic forecasts, see #5703, #5920
        ],
        # multiplicative test case does not work on negative valued data, see #9808
    }

    def __init__(
        self,
        season_length: int | list[int],
        trend_forecaster=None,
        stl_kwargs: dict | None = None,
        pred_int_kwargs: dict | None = None,
    ):
        self.season_length = season_length
        self.trend_forecaster = trend_forecaster
        self.stl_kwargs = stl_kwargs
        self.pred_int_kwargs = pred_int_kwargs

        super().__init__()

        # adapter class sets probabilistic capability as true
        # because level is present in statsforecast signature
        # happens in _check_supports_pred_int method
        # manually overriding this temporarily
        self.set_tags(
            **{"capability:pred_int": False, "capability:pred_int:insample": False}
        )

        from sklearn.base import clone

        if trend_forecaster:
            self._trend_forecaster = clone(trend_forecaster)
        else:
            self._trend_forecaster = StatsForecastAutoETS(model="ZZN")

        # checks if trend_forecaster is already wrapped with
        # StatsForecastBackAdapter
        if not isinstance(self._trend_forecaster, StatsForecastBackAdapter):
            # if trend_forecaster is sktime forecaster
            if isinstance(self._trend_forecaster, BaseForecaster):
                self._trend_forecaster = StatsForecastBackAdapter(
                    self._trend_forecaster
                )
            else:
                raise TypeError(
                    "The provided forecaster is not compatible with MSTL. Please ensure"
                    " that the forecaster you pass into the model is a sktime "
                    "forecaster."
                )

        # check if prediction interval kwargs are passed
        if self.pred_int_kwargs:
            from statsforecast.utils import ConformalIntervals

            self._trend_forecaster.prediction_intervals = ConformalIntervals(
                **self.pred_int_kwargs
            )

    def _get_statsforecast_class(self):
        from statsforecast.models import MSTL

        return MSTL

    def _get_statsforecast_params(self):
        return {
            "season_length": self.season_length,
            "trend_forecaster": self._trend_forecaster,
        }

    def _calculate_fh_for_MSTL(self, fh, y):
        """Calculate the fh to be used for MSTL model.

        Parameters
        ----------
        fh : ForecastingHorizon or None
            The forecasting horizon with the steps ahead to predict.
        y : pd.Series
            The time series data used for fitting.

        Returns
        -------
        fh : ForecastingHorizon
            The forecasting horizon to be used for MSTL model.
        """
        _fh = self._check_fh(fh)

        # Convert fh to relative if it is absolute before setting it
        _fh = _fh.to_relative(self.cutoff)

        if _fh.is_all_in_sample():
            _fh = ForecastingHorizon(y.index, is_relative=False)
            _fh = _fh.to_relative(self.cutoff)
        return _fh

    def _set_fh_to_trend_forecaster(self, fh, y):
        """Set forecasting horizon to trend forecaster if it exists.

        Parameters
        ----------
        fh : ForecastingHorizon or None
            The forecasting horizon with the steps ahead to predict.
        y : pd.Series
            The time series data used for fitting.
        """
        if fh is not None:
            _fh = self._calculate_fh_for_MSTL(fh, y)
            # pass the fh to _trend_forecaster in case it needs it
            self._trend_forecaster.set_fh(_fh)

    def check_fh(self, fh):
        """Check the fh to ensure consistency with `inner_fh` of trend forecaster."""
        inner_fh = getattr(self._trend_forecaster, "_inner_fh", None)
        _fh_for_MSTL = self._calculate_fh_for_MSTL(fh, self._cur_y)

        msg = (
            f"This is because fitting of the "
            f"forecaster {self.__class__.__name__} "
            f"depends on `fh`. "
        )

        if inner_fh and not np.array_equal(_fh_for_MSTL, inner_fh):
            # raise error if existing fh and new one don't match
            raise ValueError(
                "A different forecasting horizon `fh` has been "
                "provided from "
                "the one seen already in `fit`, in this instance of "
                f"{self.__class__.__name__}. "
                "If you want to change the forecasting "
                "horizon, please re-fit the forecaster. " + msg
            )
        super()._check_fh(fh)

    def _fit(self, y, X=None, fh=None):
        """Fit the forecaster to training data and forward fh to trend forecaster.

        Parameters
        ----------
        y : pd.Series
            Univariate target series used for fitting.
        X : pd.DataFrame, optional (default=None)
            Exogenous variables (ignored by this forecaster).
        fh : ForecastingHorizon or array-like, optional
            Forecasting horizon to be used for training.

        Returns
        -------
        self : object
            Fitted estimator instance.
        """
        self._set_fh_to_trend_forecaster(fh, y)
        return super()._fit(y=y, X=X, fh=fh)

    def _predict(self, fh, X):
        """Predict time series at future horizon.

        Internal method for making forecasting predictions.

        Parameters
        ----------
        fh : ForecastingHorizon
            The forecasting horizon with the steps ahead to predict.
        X : pd.DataFrame, optional (default=None)
            Exogenous variables.

        Returns
        -------
        y_pred : pd.DataFrame
            Predictions for the forecasting horizon.
        """
        self.check_fh(fh)
        return super()._predict(fh, X)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.
            There are currently no reserved values for forecasters.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance,
            i.e., ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid
            test instance. ``create_test_instance`` uses the first (or only)
            dictionary in ``params``
        """
        del parameter_set  # to avoid being detected as unused by ``vulture`` etc.

        try:
            _check_soft_dependencies("statsmodels")
            from sktime.forecasting.theta import ThetaForecaster

            # MSTL already decomposes seasonality; the trend forecaster must be
            # non-seasonal. Default ThetaForecaster uses multiplicative
            # deseasonalization, which fails on signed test series.
            params = [
                {
                    "season_length": [3, 12],
                    "trend_forecaster": ThetaForecaster(deseasonalize=False),
                },
                {
                    "season_length": 4,
                },
                {
                    "season_length": 4,
                    "pred_int_kwargs": {
                        "n_windows": 2,
                    },
                },
            ]
        except ModuleNotFoundError:
            from sktime.forecasting.naive import NaiveForecaster

            params = [
                {
                    "season_length": [3, 12],
                    "trend_forecaster": NaiveForecaster(),
                },
                {
                    "season_length": 4,
                },
            ]

        return params


class StatsForecastADIDA(_GeneralisedStatsForecastAdapter):
    """StatsForecast ADIDA (Aggregate-Disaggregate Intermittent Demand Approach) model.

    Direct interface to ``statsforecast.models.ADIDA`` by Nixtla.

    This estimator directly interfaces ``ADIDA``,
    from ``statsforecast`` [1]_ by Nixtla.

    Aggregate-Disagregate Intermittent Demand Approach: Uses temporal aggregation to
    reduce the number of zero observations. Once the data has been aggregated, it uses
    the optimized SES to generate the forecasts at the new level. It then breaks down
    the forecast to the original level using equal weights.

    ADIDA specializes on sparse or intermittent series are series with very few
    non-zero observations.They are notoriously hard to forecast, and so, different
    methods have been developed specifically for them.

    Parameters
    ----------
    prediction_intervals : ConformalIntervals, optional
        Information to compute conformal prediction intervals.

    References
    ----------
    .. [1] https://nixtlaverse.nixtla.io/statsforecast/docs/models/adida.html#introduction

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.statsforecast import StatsForecastADIDA
    >>> y = load_airline()
    >>> model = StatsForecastADIDA()
    >>> fitted_model = model.fit(y) # doctest: +SKIP
    >>> y_pred = fitted_model.predict(fh=3) # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["AzulGarza", "yarnabrina", "vedantag17"],
        "maintainers": ["vedantag17"],
        # "python_dependencies": "statsforecast"
        # inherited from _GeneralisedStatsForecastAdapter
        # estimator type
        # --------------
        "category": ["statistical"],
        "capability:exogenous": False,
        "capability:pred_int": True,
        "capability:pred_int:insample": True,
        "python_dependencies": ["statsforecast>=1.4.0"],
    }

    def __init__(
        self,
        prediction_intervals: object | None = None,
    ):
        self.prediction_intervals = prediction_intervals

        super().__init__()

        if prediction_intervals is None:
            self.set_tags(**{"capability:pred_int": False})
            self.set_tags(**{"capability:pred_int:insample": False})

    def _get_statsforecast_class(self):
        """Get the class of the statsforecast forecaster."""
        from statsforecast.models import ADIDA

        return ADIDA

    def _get_statsforecast_params(self):
        """Get the parameters for the statsforecast model."""
        return {
            "prediction_intervals": self.prediction_intervals,
        }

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
        del parameter_set  # to avoid being detected as unused by ``vulture`` etc.

        if _check_soft_dependencies("statsforecast", severity="none"):
            from statsforecast.utils import ConformalIntervals

            params = [
                {},
                {"prediction_intervals": ConformalIntervals()},
            ]

            return params
        else:
            return [{}, {}]


class StatsForecastSeasonalExponentialSmoothing(_GeneralisedStatsForecastAdapter):
    r"""StatsForecast Seasonal Exponential Smoothing model.

    Direct interface to ``statsforecast.models.SeasonalExponentialSmoothing``,
    from ``statsforecast`` [1]_ by Nixtla.

    Applies simple exponential smoothing separately to each position in the seasonal
    cycle, e.g., to all Januaries, all Februaries, etc, for monthly data with
    ``season_length=12``. All positions share the same smoothing parameter ``alpha``.

    For a series :math:`y_1, \dots, y_T` with season length :math:`s`, the smoothed
    values are

    .. math:: \hat{y}_{t+s} = \alpha y_t + (1 - \alpha) \hat{y}_t

    initialized with the first observation at each position in the seasonal cycle.
    Forecasts repeat the last :math:`s` smoothed values. This is a special case of the
    Holt-Winters method [2]_ [3]_ without level and trend.

    If the length of the series is not a multiple of ``season_length``, observations
    from the incomplete season at the start of the series are not used.
    If the series is shorter than ``season_length``, all forecasts are ``nan``.
    In-sample predictions are ``nan`` where no earlier observation is
    available at the same position in the seasonal cycle.

    Parameters
    ----------
    season_length : int
        Number of observations per seasonal cycle, e.g., 12 for monthly data with
        yearly seasonality.
    alpha : float
        Smoothing parameter, between 0 and 1. Larger values give more weight to recent
        observations, ``alpha=1`` is equal to the seasonal naive forecast.
    prediction_intervals : statsforecast.utils.ConformalIntervals, default=None
        Configuration for conformal prediction intervals. Required for interval
        forecasts, which are not available if ``None``.
        If its parameter ``h`` is 1, the one step ahead errors are used for all steps
        in ``fh``. Otherwise, intervals are available up to ``h`` steps ahead.

    References
    ----------
    .. [1]
        https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#seasonalexponentialsmoothing
    .. [2] Holt, C. C. (1957). Forecasting seasonals and trends by exponentially
        weighted moving averages. ONR Research Memorandum 52,
        Carnegie Institute of Technology.
    .. [3] Winters, P. R. (1960). Forecasting sales by exponentially weighted moving
        averages. Management Science, 6(3), 324-342.

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.statsforecast import (
    ...     StatsForecastSeasonalExponentialSmoothing
    ... )
    >>> y = load_airline()
    >>> forecaster = StatsForecastSeasonalExponentialSmoothing(
    ...     season_length=12, alpha=0.5
    ... )  # doctest: +SKIP
    >>> forecaster.fit(y)  # doctest: +SKIP
    StatsForecastSeasonalExponentialSmoothing(...)
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["AzulGarza", "Soumitra-32"],
        # AzulGarza for statsforecast SeasonalExponentialSmoothing
        # "maintainers" inherited from _GeneralisedStatsForecastAdapter
        # estimator type
        # --------------
        "category": ["statistical"],
        "capability:exogenous": False,
        "capability:pred_int": True,
        "capability:pred_int:insample": False,
        "python_dependencies": ["statsforecast>=1.6.0"],
        # CI and test flags
        # -----------------
        "tests:specific": ["sktime.forecasting.tests.test_statsforecast"],
    }

    def __init__(
        self,
        season_length: int,
        alpha: float,
        prediction_intervals: object | None = None,
    ):
        self.season_length = season_length
        self.alpha = alpha
        self.prediction_intervals = prediction_intervals

        super().__init__()

    def _get_statsforecast_class(self):
        """Get the class of the statsforecast forecaster."""
        from statsforecast.models import SeasonalExponentialSmoothing

        return SeasonalExponentialSmoothing

    def _check_supports_pred_int(self) -> dict[str, bool]:
        """Check if prediction intervals will work with forecaster.

        Overrides the signature based check of the adapter: statsforecast computes
        intervals only if ``prediction_intervals`` is passed, and never in-sample.

        Returns
        -------
        dict of bool
            Whether intervals are supported, with keys ``"int_in_sample"``, ``"int"``.
        """
        return {"int_in_sample": False, "int": self.prediction_intervals is not None}

    def _fit(self, y, X, fh):
        """Fit forecaster to training data.

        Parameters
        ----------
        y : pd.Series
            Time series to which to fit the forecaster.
        X : ignored, exogeneous data is not supported
        fh : ignored, not required in fit

        Returns
        -------
        self : reference to self
        """
        super()._fit(y, X, fh)

        # statsforecast does not store fitted values if y is shorter than season_length,
        # and then fails in predict_in_sample
        self._fitted_forecaster.model_.setdefault("fitted", np.full(len(y), np.nan))

        return self

    def _predict_interval(self, fh, X, coverage):
        """Compute/return prediction quantiles for a forecast.

        statsforecast can compute conformal intervals only for exactly
        ``prediction_intervals.h`` steps, unless that is 1. Hence, this computes
        intervals for all of these steps, and then selects those in ``fh``.

        Parameters
        ----------
        fh : guaranteed to be ForecastingHorizon
            The forecasting horizon with the steps ahead to predict.
        X : ignored, exogeneous data is not supported
        coverage : list of float (guaranteed not None and floats in [0,1] interval)
           nominal coverage(s) of predictive interval(s)

        Returns
        -------
        pred_int : pd.DataFrame
            Interval forecasts, in the format specified in the base class.
        """
        if not fh.is_all_out_of_sample(self.cutoff):
            raise NotImplementedError(
                f"{type(self).__name__} does not support in-sample prediction "
                "intervals, but fh contains in-sample steps."
            )

        h = self.prediction_intervals.h
        max_step = fh.to_relative(self.cutoff)[-1]
        if 1 < h < max_step:
            raise ValueError(
                f"{type(self).__name__} can compute prediction intervals only up to "
                f"{h} steps ahead, as set by h in prediction_intervals, but fh "
                f"contains step {max_step}. Increase h to at least {max_step}."
            )

        # int avoids overflow in + 1 if fh has a small integer type, e.g., int8
        fh_all_steps = ForecastingHorizon(range(1, int(max(h, max_step)) + 1))
        pred_int = super()._predict_interval(fh_all_steps, X, coverage)
        pred_int = pred_int.iloc[fh.to_indexer(self.cutoff)]
        pred_int.index = fh.to_absolute_index(self.cutoff)
        return pred_int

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
        del parameter_set  # to avoid being detected as unused by ``vulture`` etc.

        params = [
            {"season_length": 1, "alpha": 0.5},
            {"season_length": 4, "alpha": 0.1},
        ]

        if _check_soft_dependencies("statsforecast", severity="none"):
            from statsforecast.utils import ConformalIntervals

            params.append(
                {
                    "season_length": 2,
                    "alpha": 0.9,
                    "prediction_intervals": ConformalIntervals(n_windows=2, h=5),
                }
            )

        return params
