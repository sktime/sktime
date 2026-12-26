"""Base class for forecasting tuners."""

import numpy as np
import pandas as pd
from sklearn.model_selection import check_cv

from sktime.datatypes import get_cutoff, mtype_to_scitype, update_data
from sktime.exceptions import NotFittedError
from sktime.forecasting.base._delegate import _DelegatedForecaster
from sktime.forecasting.model_evaluation import evaluate
from sktime.forecasting.stream._update import _StreamDataPoolMixin
from sktime.utils.parallel import parallelize
from sktime.utils.validation.forecasting import check_scoring
from sktime.utils.warnings import warn


class BaseGridSearch(_StreamDataPoolMixin, _DelegatedForecaster):
    _tags = {
        "authors": ["mloning", "fkiraly", "aiwalter"],
        "capability:multivariate": True,
        "requires-fh-in-fit": False,
        "capability:missing_values": False,
        "capability:exogenous": True,
        "capability:pred_int": True,
        "capability:pred_int:insample": True,
        "capability:update": True,
    }

    def __init__(
        self,
        forecaster,
        cv,
        scoring=None,
        strategy="refit",
        update_behaviour="full_refit",
        refit=False,
        tune_by_instance=False,
        tune_by_variable=False,
        verbose=0,
        return_n_best_forecasters=1,
        error_score=np.nan,
        backend="loky",
        backend_params=None,
        n_jobs="deprecated",
    ):
        self.forecaster = forecaster
        self.cv = cv
        self.strategy = strategy
        self.backend = backend
        self.refit = refit
        self.scoring = scoring
        self.verbose = verbose
        self.return_n_best_forecasters = return_n_best_forecasters
        self.update_behaviour = update_behaviour
        self.error_score = error_score
        self.tune_by_instance = tune_by_instance
        self.tune_by_variable = tune_by_variable
        self.backend_params = backend_params
        self.n_jobs = n_jobs

        super().__init__()

        self._init_stream_data_pool()

    def __post_init__(self):
        """Post-init constructor logic, can be used by inheriting classes.

        This method should be used for:

        * parameter validation
        * initialization logic beyond self.param = param
        * any soft dependency imports in the constructor
        """
        self._set_delegated_tags(self.forecaster)

        tags_to_clone = ["y_inner_mtype", "X_inner_mtype"]
        self.clone_tags(self.forecaster, tags_to_clone)
        self._extend_to_all_scitypes("y_inner_mtype")
        self._extend_to_all_scitypes("X_inner_mtype")

        # this ensures univariate broadcasting over variables
        # if tune_by_variable is True
        if self.tune_by_variable:
            self.set_tags(**{"capability:multivariate": False})

        # todo 2.0.0: check if this is still necessary
        # n_jobs is deprecated, left due to use in tutorials, books, blog posts
        if self.n_jobs != "deprecated":
            warn(
                f"Parameter n_jobs of {self.__class__.__name__} has been removed "
                "in sktime 0.27.0 and is no longer used. It is ignored when passed. "
                "Instead, the backend and backend_params parameters should be used "
                "to pass n_jobs or other parallelization parameters.",
                obj=self,
                stacklevel=2,
            )

    # attribute for _DelegatedForecaster, which then delegates
    #     all non-overridden methods are same as of getattr(self, _delegate_name)
    #     see further details in _DelegatedForecaster docstring
    _delegate_name = "best_forecaster_"

    def _extend_to_all_scitypes(self, tagname):
        """Ensure mtypes for all scitypes are in the tag with tagname.

        Mutates self tag with name ``tagname``.
        If no mtypes are present of a time series scitype, adds a pandas based one.
        If only univariate pandas scitype is present for Series ("pd.Series"),
        also adds the multivariate one ("pd.DataFrame").

        If tune_by_instance is True, only Series mtypes are added,
        and potentially present Panel or Hierarchical mtypes are removed.

        Parameters
        ----------
        tagname : str, name of the tag. Should be "y_inner_mtype" or "X_inner_mtype".

        Returns
        -------
        None (mutates tag in self)
        """
        tagval = self.get_tag(tagname)
        if not isinstance(tagval, list):
            tagval = [tagval]
        scitypes = mtype_to_scitype(tagval, return_unique=True)
        # if no Series mtypes are present, add pd.DataFrame
        if "Series" not in scitypes:
            tagval = tagval + ["pd.DataFrame"]
        # ensure we have a Series mtype capable of multivariate
        elif "pd.Series" in tagval and "pd.DataFrame" not in tagval:
            tagval = ["pd.DataFrame"] + tagval
        # if no Panel mtypes are present, add pd.DataFrame based one
        if "Panel" not in scitypes:
            tagval = tagval + ["pd-multiindex"]
        # if no Hierarchical mtypes are present, add pd.DataFrame based one
        if "Hierarchical" not in scitypes:
            tagval = tagval + ["pd_multiindex_hier"]

        if self.tune_by_instance:
            tagval = [x for x in tagval if mtype_to_scitype(x) == "Series"]

        self.set_tags(**{tagname: tagval})

    def _get_fitted_params(self):
        """Get fitted parameters.

        Returns
        -------
        fitted_params : dict
            A dict containing the best hyper parameters and the parameters of
            the best estimator (if available), merged together with the former
            taking precedence.
        """
        fitted_params = {}
        try:
            fitted_params = self.best_forecaster_.get_fitted_params()
        except NotImplementedError:
            pass
        fitted_params = {**fitted_params, **self.best_params_}
        fitted_params.update(self._get_fitted_params_default())

        return fitted_params

    def _run_search(self, evaluate_candidates):
        raise NotImplementedError("abstract method")

    def _fit(self, y, X, fh):
        """Fit to training data.

        Parameters
        ----------
        y : pd.Series
            Target time series to which to fit the forecaster.
        fh : int, list or np.array, optional (default=None)
            The forecasters horizon with the steps ahead to predict.
        X : pd.DataFrame, optional (default=None)
            Exogenous variables are ignored

        Returns
        -------
        self : returns an instance of self.
        """
        cv = check_cv(self.cv)

        scoring = check_scoring(self.scoring, obj=self)
        scoring_name = f"test_{scoring.name}"

        backend = self.backend
        backend_params = self.backend_params if self.backend_params else {}

        def evaluate_candidates(candidate_params):
            candidate_params = list(candidate_params)

            if self.verbose > 0:
                n_candidates = len(candidate_params)
                n_splits = cv.get_n_splits(y)
                print(
                    f"Fitting {n_splits} folds for each of {n_candidates} candidates,"
                    f" totalling {n_candidates * n_splits} fits"
                )

            # Set meta variables for parallelization.
            meta = {}
            meta["forecaster"] = self.forecaster
            meta["y"] = y
            meta["X"] = X
            meta["cv"] = cv
            meta["strategy"] = self.strategy
            meta["scoring"] = scoring
            meta["error_score"] = self.error_score
            meta["scoring_name"] = scoring_name

            out = parallelize(
                fun=_fit_and_score,
                iter=candidate_params,
                meta=meta,
                backend=backend,
                backend_params=backend_params,
            )

            if len(out) < 1:
                raise ValueError(
                    "No fits were performed. "
                    "Was the CV iterator empty? "
                    "Were there no candidates?"
                )

            return out

        # Run grid-search cross-validation.
        results = self._run_search(evaluate_candidates)

        results = pd.DataFrame(results)

        # Rank results, according to whether greater is better for the given scoring.
        results[f"rank_{scoring_name}"] = results.loc[:, f"mean_{scoring_name}"].rank(
            ascending=scoring.get_tag("lower_is_better")
        )

        self.cv_results_ = results

        # Select best parameters.
        self.best_index_ = results.loc[:, f"rank_{scoring_name}"].argmin()
        # Raise error if all fits in evaluate failed because all score values are NaN.
        if self.best_index_ == -1:
            raise NotFittedError(
                f"""All fits of forecaster failed,
                set error_score='raise' to see the exceptions.
                Failed forecaster: {self.forecaster}"""
            )
        self.best_score_ = results.loc[self.best_index_, f"mean_{scoring_name}"]
        self.best_params_ = results.loc[self.best_index_, "params"]
        self.best_forecaster_ = self.forecaster.clone().set_params(**self.best_params_)

        # Refit model with best parameters.
        if self.refit:
            self.best_forecaster_.fit(y=y, X=X, fh=fh)

        # Sort values according to rank
        results = results.sort_values(
            by=f"rank_{scoring_name}",
            ascending=True,
        )
        # Select n best forecaster
        self.n_best_forecasters_ = []
        self.n_best_scores_ = []
        _forecasters_to_return = min(self.return_n_best_forecasters, len(results.index))
        if _forecasters_to_return == -1:
            _forecasters_to_return = len(results.index)
        for i in range(_forecasters_to_return):
            params = results["params"].iloc[i]
            rank = results[f"rank_{scoring_name}"].iloc[i]
            rank = str(int(rank))
            forecaster = self.forecaster.clone().set_params(**params)
            # Refit model with best parameters.
            if self.refit:
                forecaster.fit(y=y, X=X, fh=fh)
            self.n_best_forecasters_.append((rank, forecaster))
            # Save score
            score = results[f"mean_{scoring_name}"].iloc[i]
            self.n_best_scores_.append(score)

        return self

    def _predict(self, fh, X):
        """Forecast time series at future horizon.

        private _predict containing the core logic, called from predict

        State required:
            Requires state to be "fitted".

        Accesses in self:
            Fitted model attributes ending in "_"
            self.cutoff

        Parameters
        ----------
        fh : guaranteed to be ForecastingHorizon or None, optional (default=None)
            The forecasting horizon with the steps ahead to predict.
            If not passed in _fit, guaranteed to be passed here
        X : pd.DataFrame, optional (default=None)
            Exogenous time series

        Returns
        -------
        y_pred : pd.Series
            Point predictions
        """
        if not self.refit:
            raise RuntimeError(
                f"In {self.__class__.__name__}, refit must be True to make predictions,"
                f" but found refit=False. If refit=False, {self.__class__.__name__} can"
                " be used only to tune hyper-parameters, as a parameter estimator."
            )
        return super()._predict(fh=fh, X=X)

    def _update_y_X(self, y, X=None, enforce_index_type=None):
        """Update cutoff, and pool all data seen if ``update`` re-tunes on it."""
        remember_data = self.get_config()["remember_data"]
        is_pooled = remember_data or self.update_behaviour == "full_refit"
        # numpy data has no time index, after conversion to pandas it always starts at 0
        has_index = not (
            isinstance(y, np.ndarray)
            or isinstance(X, np.ndarray)
            or self._y_mtype_last_seen in ["np.ndarray", "numpy3D", "numpyflat"]
        )
        # to tune again, all data seen must fit together in one pool
        fits_in_pool = not self.is_fitted or (
            has_index
            and self._pool_is_complete
            and _get_format(y) == _get_format(self._y)
            and _get_format(X) == _get_format(self._X)
        )
        self._pool_is_complete = is_pooled and has_index and fits_in_pool
        extends_pool = self.is_fitted and self._pool_is_complete
        y_seen = update_data(self._y) if extends_pool else None
        super()._update_y_X(y=y, X=X, enforce_index_type=enforce_index_type)
        # with remember_data, the call above has already added y and X to the pool
        if self._pool_is_complete and not remember_data:
            self._update_stream_data_pool(y, X)
        # with a new gap, fit can fail, for example as dates then have no frequency
        if extends_pool:
            self._y, self._pool_is_complete = _keep_freq(self._y, y_seen)

    def _update(self, y, X=None, update_params=True):
        """Update time series to incremental training data.

        Parameters
        ----------
        y : sktime time series object
            guaranteed to be of a type in self.get_tag("y_inner_mtype")
            Time series with which to update the forecaster.

            * if self.get_tag("capability:multivariate")==False:
              guaranteed to be univariate (e.g., single-column for DataFrame)
            * if self.get_tag("capability:multivariate")==True: no restrictions apply,
              the method should handle uni- and multivariate y appropriately

        X : optional (default=None)
            guaranteed to be of a type in self.get_tag("X_inner_mtype")
            Exogeneous time series for the forecast
        update_params : bool, optional (default=True)
            whether model parameters should be updated

        Returns
        -------
        self : reference to self
        """
        update_behaviour = self.update_behaviour

        tune_again = update_behaviour == "full_refit" and update_params
        # in a backtest, y can end before data seen earlier, which must not be used
        if tune_again and self._pool_is_complete and _ends_with(self._y, y):
            y, X = self._y, self._X
            if X is not None:
                # X can have more rows than y, such as those of the horizon
                X = X.loc[y.index]
            self._fit(y=y, X=X, fh=self._fh)
        elif update_behaviour in ["full_refit", "inner_only"]:
            if tune_again:
                warn(
                    f"update of {self.__class__.__name__} did not tune again, it only "
                    "updated the best forecaster. To tune again on all data seen, y "
                    "and X must not be numpy arrays, also not inside the forecaster, "
                    "and must have the same type, columns, index type and level names "
                    "as in fit. X must be passed every time or never, new data must "
                    "not leave a gap in the time index, no series in y may end before "
                    "data seen earlier, and update_behaviour must not change.",
                    obj=self,
                )
            self.best_forecaster_.update(y=y, X=X, update_params=update_params)
        elif update_behaviour == "no_update":
            self.best_forecaster_.update(y=y, X=X, update_params=False)
        else:
            raise ValueError(
                'update_behaviour must be one of "full_refit", "inner_only",'
                f' or "no_update", but found {update_behaviour}'
            )
        return self

    def _update_predict_single(self, y, fh, X=None, update_params=True):
        """Update as set by ``update_behaviour``, then make forecasts."""
        self._update(y=y, X=X, update_params=update_params)
        return self._predict(fh=fh, X=X)


def _get_format(data):
    """Get what must be the same in data to combine it: types, columns, level names."""
    data = update_data(data)  # converts to a format of the pool
    if data is None:
        return None
    is_panel = isinstance(data.index, pd.MultiIndex)
    levels = data.index.levels if is_panel else [data.index]
    return (
        type(data),
        list(data.columns) if isinstance(data, pd.DataFrame) else None,
        [level.dtype for level in levels],
        list(data.index.names) if is_panel else None,
    )


def _keep_freq(pool, y_seen):
    """Set frequency of dates in pool to that of y_seen, and check for new gaps."""
    freq = _get_freq(y_seen)
    if freq is not None:
        is_panel = isinstance(pool.index, pd.MultiIndex)
        index = pool.index.remove_unused_levels() if is_panel else pool.index
        # this is a copy without the frequency that pandas can set in the pool
        dates = pd.DatetimeIndex(index.levels[-1] if is_panel else index, freq=None)
        try:
            dates.freq = freq
        except ValueError:  # dates in pool do not have this frequency
            return pool, False
        pool = pool.set_axis(index.set_levels(dates, level=-1) if is_panel else dates)
    return pool, _get_series_with_gaps(pool) <= _get_series_with_gaps(y_seen)


def _get_freq(data):
    """Get the frequency that is set for the dates in data, None if there is none."""
    is_panel = isinstance(data.index, pd.MultiIndex)
    times = data.index.levels[-1] if is_panel else data.index
    return times.freq if isinstance(times, pd.DatetimeIndex) else None


def _get_series_with_gaps(data):
    """Get the names of the series in data with a gap in the time index."""
    freq = _get_freq(data)

    def has_gap(times):
        if not isinstance(times, pd.DatetimeIndex):
            return len(np.unique(np.diff(times.astype("int64")))) > 1
        if freq is not None:
            return len(times) < len(pd.date_range(times[0], times[-1], freq=freq))
        # infer_freq needs at least three dates
        return len(times) > 2 and pd.infer_freq(times) is None

    times = data.index.get_level_values(-1)
    levels = list(range(data.index.nlevels - 1))
    series = data.groupby(level=levels).indices if levels else {None: slice(None)}
    return {name for name, rows in series.items() if has_gap(times[rows])}


def _ends_with(pool, y):
    """Check that y, or each series in y, ends at its last time point in pool."""
    y = update_data(y)  # converts to a format of the pool
    if isinstance(y.index, pd.MultiIndex):
        levels = list(range(y.index.nlevels - 1))
        ends = y.groupby(level=levels).tail(1).index
        return ends.isin(pool.groupby(level=levels).tail(1).index).all()
    return get_cutoff(y) == get_cutoff(pool)


def _fit_and_score(params, meta):
    """Fit and score forecaster with given parameters.

    Root level function for parallelization, called from
    BaseGridSearchCV._fit, evaluate_candidates, within parallelize.
    """
    meta = meta.copy()
    scoring_name = meta.pop("scoring_name")

    # Set parameters.
    forecaster = meta.pop("forecaster").clone()
    forecaster.set_params(**params)

    # Evaluate.
    out = evaluate(forecaster, **meta)

    # Filter columns.
    out = out.filter(items=[scoring_name, "fit_time", "pred_time"], axis=1)

    # Aggregate results.
    out = out.mean()
    out = out.add_prefix("mean_")

    # Add parameters to output table.
    out["params"] = params

    return out
