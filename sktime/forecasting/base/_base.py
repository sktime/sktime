# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Base class template for forecaster scitype.

    class name: BaseForecaster

Scitype defining methods:
    fitting            - fit(y, X=None, fh=None)
    forecasting        - predict(fh=None, X=None)
    updating           - update(y, X=None, update_params=True)

Convenience methods:
    fit&forecast       - fit_predict(y, X=None, fh=None)
    update&forecast    - update_predict(cv=None, X=None, update_params=True)
    forecast residuals - predict_residuals(y, X=None, fh=None)
    forecast scores    - score(y, X=None, fh=None)

Optional, special capability methods (check capability tags if available):
    forecast intervals    - predict_interval(fh=None, X=None, coverage=0.90)
    forecast quantiles    - predict_quantiles(fh=None, X=None, alpha=[0.05, 0.95])
    forecast variance     - predict_var(fh=None, X=None, cov=False)
    distribution forecast - predict_proba(fh=None, X=None, marginal=True)

Inspection methods:
    hyper-parameter inspection  - get_params()
    fitted parameter inspection - get_fitted_params()
    current ForecastingHorizon  - fh
    current cutoff              - cutoff

State:
    fitted model/strategy   - by convention, any attributes ending in "_"
    fitted state flag       - is_fitted (property)
    fitted state inspection - check_is_fitted()
"""

__author__ = [
    "big-o",
    "ciaran-g",
    "fkiraly",
    "miraep8",
    "mloning",
    "simonblanke",
    "sveameyer13",
]

__all__ = ["BaseForecaster"]

from copy import deepcopy
from itertools import product

import numpy as np
import pandas as pd
from skbase.utils.dependencies import _check_estimator_deps, _check_soft_dependencies

from sktime.base import BaseEstimator
from sktime.base._pretrain import _PretrainMixin
from sktime.base._proba import _PredictProbaMixin
from sktime.datatypes import (
    check_is_error_msg,
    check_is_scitype,
    convert_to,
    get_cutoff,
    mtype_to_scitype,
    prepare_VectorizedDF,
    scitype_to_mtype,
    update_data,
)
from sktime.datatypes._dtypekind import DtypeKind
from sktime.forecasting.base._fh import (
    ForecastingHorizon,
    _filter_df_by_instances,
    _instances_equal,
    _resolve_instances,
    _typed_key,
)
from sktime.utils.datetime import _shift
from sktime.utils.validation.forecasting import check_alpha, check_cv, check_fh, check_X
from sktime.utils.validation.series import check_equal_time_index
from sktime.utils.warnings import warn

DEFAULT_ALPHA = 0.05


def _coerce_to_list(obj):
    """Return [obj] if obj is not a list, otherwise obj."""
    if not isinstance(obj, list):
        return [obj]
    else:
        return obj


class BaseForecaster(_PretrainMixin, _PredictProbaMixin, BaseEstimator):
    """Base forecaster template class.

    The base forecaster specifies the methods and method signatures that all forecasters
    have to implement.

    Specific implementations of these methods is deferred to concrete forecasters.
    """

    # default tag values - these typically make the "safest" assumption
    # for more extensive documentation, see extension_templates/forecasting.py
    _tags = {
        # packaging info
        # --------------
        "authors": "sktime developers",  # author(s) of the object
        "maintainers": "sktime developers",  # current maintainer(s) of the object
        "python_version": None,  # PEP 440 python version specifier to limit versions
        "python_dependencies": None,  # str or list of str, package soft dependencies
        # estimator type
        # --------------
        "category": ["statistical"],  # see sktime.registry._tags.category
        "object_type": "forecaster",  # type of object
        "capability:multivariate": False,  # which y are fine? False/True
        "capability:exogenous": True,  # does estimator ignore the exogenous X?
        "capability:insample": True,  # can the estimator make in-sample predictions?
        "capability:pred_int": False,  # can the estimator produce prediction intervals?
        "capability:pred_int:insample": True,  # if yes, also for in-sample horizons?
        "capability:missing_values": False,  # can estimator handle missing data?
        "capability:non_contiguous_X": True,  # support non-contiguous X?
        "capability:update": False,  # can the estimator update its state with new data?
        "y_inner_mtype": "pd.Series",  # which types do _fit/_predict, support for y?
        "X_inner_mtype": "pd.DataFrame",  # which types do _fit/_predict, support for X?
        "requires-fh-in-fit": True,  # is forecasting horizon already required in fit?
        "X-y-must-have-same-index": True,  # can estimator handle different X/y index?
        "enforce_index_type": None,  # index type that needs to be enforced in X/y
        "fit_is_empty": False,  # is fit empty and can be skipped?
        "capability:categorical_in_X": True,
        # does the forecaster natively support categorical in exogenous X?
        "capability:unequal_length": True,  # can forecaster handle unequal length TS?
    }

    # configs and default config values
    # see set_config documentation for details
    _config = {
        "backend:parallel": None,  # parallelization backend for broadcasting
        #  {None, "dask", "loky", "multiprocessing", "threading"}
        #  None: no parallelization
        #  "loky", "multiprocessing" and "threading": uses `joblib` Parallel loops
        #  "joblib": uses custom joblib backend, set via `joblib_backend` tag
        #  "dask": uses `dask`, requires `dask` package in environment
        #  "ray": uses `ray`, requires `ray` package in environment
        "backend:parallel:params": None,  # params for parallelization backend
        "remember_data": False,  # whether to remember data in fit - self._X, self._y
    }

    _config_doc = {
        "remember_data": """
        remember_data : bool, default=True
            whether self._X and self._y are stored in fit, and updated
            in update. If True, self._X and self._y are stored and updated.
            If False, self._X and self._y are not stored and updated.
            This reduces serialization size when using save,
            but the default ``update`` with ``update_params=True`` will not
            refit (only the cutoff advances) and will warn; use
            ``UpdateRefitsEvery`` from ``sktime.forecasting.stream`` to pool
            and refit explicitly.
        """,
    }

    def __init__(self):
        # forecasting horizon
        self._fh = None
        self._cutoff = None  # reference point for relative fh
        self._fitted_instance_index = None

        self._converter_store_y = dict()  # storage dictionary for in/output conversion

        self._state = "new"

        super().__init__()

        if self.get_config()["remember_data"]:
            self._y = None
            self._X = None

        # this block has a double purpose:
        # - emit a warning if dependencies are not met, but allow instantiation
        # - if dependencies are met, call __post_init__ used by inheriting classes
        if _check_estimator_deps(self, severity="warning"):
            self.__post_init__()

    def __post_init__(self):
        """Post-init constructor logic, can be used by inheriting classes.

        This method should be used for:

        * parameter validation
        * initialization logic beyond self.param = param
        * any soft dependency imports in the constructor
        """
        pass

    def _strip_fh_instances(self, fh):
        """Return ``fh`` with ``instances=None`` when present."""
        if fh is not None and fh.instances is not None:
            return fh._new(instances=None)
        return fh

    def _set_fitted_instance_index(self, y_inner, y_schema):
        """Store unique fitted Panel/Hierarchical instance keys for fh validation."""
        if y_schema is not None:
            if y_schema.is_scitype == "Series":
                inst_idx = None
            elif y_schema.iterate_as == "Series":
                inst_idx = y_schema.iter_indices[0]
            else:
                inst_idx = y_inner.index.droplevel(-1).unique()
        else:
            y_scitype = self._y_metadata.get("scitype")
            if y_scitype in ("Panel", "Hierarchical"):
                if isinstance(getattr(y_inner, "index", None), pd.MultiIndex):
                    inst_idx = y_inner.index.droplevel(-1).unique()
                else:
                    y_mi = convert_to(
                        y_inner,
                        to_type=["pd-multiindex", "pd_multiindex_hier"],
                        as_scitype=y_scitype,
                    )
                    inst_idx = y_mi.index.droplevel(-1).unique()
            else:
                inst_idx = None
        self._fitted_instance_index = inst_idx

    def _resolve_fh_instances(self, fh):
        """Resolve ``fh.instances`` against fitted Panel/Hierarchical instances."""
        if fh is None or fh.instances is None:
            return None
        return _resolve_instances(self._fitted_instance_index, fh.instances)

    def _validate_global_X_for_instances(self, X_inner, matched_instances):
        """Validate exogenous ``X`` for non-vectorized global subset prediction."""
        if (
            matched_instances is None
            or X_inner is None
            or not isinstance(getattr(X_inner, "index", None), pd.MultiIndex)
        ):
            return X_inner

        x_inst_idx = X_inner.index.droplevel(-1).unique()
        x_keys = {_typed_key(key) for key in x_inst_idx}

        missing_requested = [
            key for key in matched_instances if _typed_key(key) not in x_keys
        ]
        if missing_requested:
            raise ValueError(
                f"Requested instance(s) {missing_requested!r} not found in "
                "exogenous `X`."
            )

        if (
            self.get_tag("capability:exogenous", False)
            and self._fitted_instance_index is not None
        ):
            missing_fitted = [
                key
                for key in self._fitted_instance_index
                if _typed_key(key) not in x_keys
            ]
            if missing_fitted:
                raise ValueError(
                    "Non-vectorized global forecasters with exogenous `X` require "
                    "all fitted instances in `X` during prediction (whereas "
                    "vectorized local forecasters accept subset `X`). Missing fitted "
                    f"instance(s) from `X`: {missing_fitted!r}."
                )

        return X_inner

    def _filter_output_by_instances(self, y_pred, matched_instances):
        """Filter a global Panel/Hierarchical forecast to ``matched_instances``."""
        if matched_instances is None:
            return y_pred
        if isinstance(getattr(y_pred, "index", None), pd.MultiIndex):
            return _filter_df_by_instances(y_pred, matched_instances)
        y_scitype = self._y_metadata.get("scitype")
        y_pred_mi = convert_to(
            y_pred,
            to_type=["pd-multiindex", "pd_multiindex_hier"],
            as_scitype=y_scitype,
        )
        return _filter_df_by_instances(y_pred_mi, matched_instances)

    def _filter_dist_by_instances(self, pred_dist, matched_instances):
        """Filter a global predictive distribution to ``matched_instances``."""
        if (
            matched_instances is None
            or not hasattr(pred_dist, "index")
            or not isinstance(pred_dist.index, pd.MultiIndex)
        ):
            return pred_dist
        if pred_dist.index.nlevels - 1 <= 0:
            return pred_dist
        groups = {}
        for pos, key in enumerate(pred_dist.index.droplevel(-1)):
            groups.setdefault(_typed_key(key), []).append(pos)
        missing = [key for key in matched_instances if _typed_key(key) not in groups]
        if missing:
            raise ValueError(
                f"Requested instance(s) {missing!r} not found in "
                "prediction distribution."
            )
        row_iloc = [pos for key in matched_instances for pos in groups[_typed_key(key)]]
        if row_iloc == list(range(len(pred_dist.index))):
            return pred_dist
        return pred_dist.iloc[row_iloc]

    def _prepare_vectorized_predict_subset(self, X, fh, matched_instances):
        """Subset vectorized schema, forecasters, ``X``, and ``fh``."""
        if matched_instances is None:
            return self._y_schema, self.forecasters_, X, fh, False

        iter_row_ix = self._y_schema.iter_indices[0]
        if iter_row_ix is None:
            if self._fitted_instance_index is None:
                _resolve_instances(None, matched_instances)
            X_inner, X_schema = X if isinstance(X, tuple) else (X, None)
            X_checked = self._validate_global_X_for_instances(
                X_inner, matched_instances
            )
            pred_X = (X_checked, X_schema) if isinstance(X, tuple) else X_checked
            inner_fh = self._strip_fh_instances(fh)
            return self._y_schema, self.forecasters_, pred_X, inner_fh, True

        if self._y_schema.iterate_as == "Series":
            target_row_ix = matched_instances
            needs_post_filter = False
        else:
            n_outer = iter_row_ix.nlevels
            outer_keys = []
            seen_outer = set()
            for key in matched_instances:
                outer_key = key[0] if n_outer == 1 else key[:n_outer]
                tkey = _typed_key(outer_key)
                if tkey not in seen_outer:
                    seen_outer.add(tkey)
                    outer_keys.append(outer_key)
            if n_outer == 1:
                target_row_ix = pd.Index(outer_keys, name=iter_row_ix.name)
            else:
                target_row_ix = pd.MultiIndex.from_tuples(
                    outer_keys, names=iter_row_ix.names
                )
            needs_post_filter = True

        pred_schema = self._y_schema.subset_rows(target_row_ix)
        pred_forecasters = self.forecasters_.loc[target_row_ix]

        X_inner, X_schema = X if isinstance(X, tuple) else (X, None)
        if X_inner is not None and hasattr(X_schema, "subset_rows"):
            if (
                needs_post_filter
                and matched_instances.nlevels == X_inner.index.nlevels - 1
            ):
                _filter_df_by_instances(
                    X_inner, matched_instances, context="exogenous `X`"
                )
            X_sub = _filter_df_by_instances(
                X_inner,
                target_row_ix,
                n_inst_levels=target_row_ix.nlevels,
                context="exogenous `X`",
            )
            pred_X = (X_sub, X_schema.subset_rows(target_row_ix))
        else:
            pred_X = X

        inner_fh = self._strip_fh_instances(fh)
        return pred_schema, pred_forecasters, pred_X, inner_fh, needs_post_filter

    def _dispatch_predict_method(
        self, methodname, fh, X_inner, X_schema, **method_kwargs
    ):
        """Run private or vectorized predict method with ``fh.instances`` support."""
        matched_instances = self._resolve_fh_instances(fh)
        if not self._is_vectorized:
            X_checked = self._validate_global_X_for_instances(
                X_inner, matched_instances
            )
            inner_fh = self._strip_fh_instances(fh)
            prev_fh = self._fh
            try:
                res = getattr(self, f"_{methodname}")(
                    fh=inner_fh, X=X_checked, **method_kwargs
                )
            finally:
                self._fh = prev_fh
            return self._filter_output_by_instances(res, matched_instances)
        return self._vectorize(
            methodname,
            fh=fh,
            X=(X_inner, X_schema),
            matched_instances=matched_instances,
            **method_kwargs,
        )

    def __mul__(self, other):
        """Magic * method, return (right) concatenated TransformedTargetForecaster.

        Implemented for ``other`` being a transformer, otherwise returns
        ``NotImplemented``.

        Parameters
        ----------
        other: ``sktime`` transformer, must inherit from BaseTransformer
            otherwise, ``NotImplemented`` is returned

        Returns
        -------
        TransformedTargetForecaster object,
            concatenation of ``self`` (first) with ``other`` (last).
            not nested, contains only non-TransformerPipeline ``sktime`` transformers
        """
        from sktime.forecasting.compose import TransformedTargetForecaster
        from sktime.transformations.adapt import TabularToSeriesAdaptor
        from sktime.transformations.base import BaseTransformer
        from sktime.utils.sklearn import is_sklearn_transformer

        # we wrap self in a pipeline, and concatenate with the other
        #   the TransformedTargetForecaster does the rest, e.g., dispatch on other
        if isinstance(other, BaseTransformer):
            self_as_pipeline = TransformedTargetForecaster(steps=[self])
            return self_as_pipeline * other
        elif is_sklearn_transformer(other):
            return self * TabularToSeriesAdaptor(other)
        else:
            return NotImplemented

    def __rmul__(self, other):
        """Magic * method, return (left) concatenated TransformedTargetForecaster.

        Implemented for ``other`` being a transformer, otherwise returns
        ``NotImplemented``.

        Parameters
        ----------
        other: ``sktime`` transformer, must inherit from BaseTransformer
            otherwise, ``NotImplemented`` is returned

        Returns
        -------
        TransformedTargetForecaster object,
            concatenation of ``other`` (first) with ``self`` (last).
            not nested, contains only non-TransformerPipeline ``sktime`` steps
        """
        from sktime.forecasting.compose import TransformedTargetForecaster
        from sktime.transformations.adapt import TabularToSeriesAdaptor
        from sktime.transformations.base import BaseTransformer
        from sktime.utils.sklearn import is_sklearn_transformer

        # we wrap self in a pipeline, and concatenate with the other
        #   the TransformedTargetForecaster does the rest, e.g., dispatch on other
        if isinstance(other, BaseTransformer):
            self_as_pipeline = TransformedTargetForecaster(steps=[self])
            return other * self_as_pipeline
        elif is_sklearn_transformer(other):
            return TabularToSeriesAdaptor(other) * self
        else:
            return NotImplemented

    def __rpow__(self, other):
        """Magic ** method, return (left) concatenated ForecastingPipeline.

        Implemented for ``other`` being a transformer, otherwise returns
        ``NotImplemented``.

        Parameters
        ----------
        other: ``sktime`` transformer, must inherit from BaseTransformer
            otherwise, ``NotImplemented`` is returned

        Returns
        -------
        TransformedTargetForecaster object,
            concatenation of ``other`` (first) with ``self`` (last).
            not nested, contains only non-TransformerPipeline ``sktime`` steps
        """
        from sktime.forecasting.compose import ForecastingPipeline
        from sktime.transformations.adapt import TabularToSeriesAdaptor
        from sktime.transformations.base import BaseTransformer
        from sktime.utils.sklearn import is_sklearn_transformer

        # we wrap self in a pipeline, and concatenate with the other
        #   the ForecastingPipeline does the rest, e.g., dispatch on other
        if isinstance(other, BaseTransformer):
            self_as_pipeline = ForecastingPipeline(steps=[self])
            return other**self_as_pipeline
        elif is_sklearn_transformer(other):
            return TabularToSeriesAdaptor(other) ** self
        else:
            return NotImplemented

    def __or__(self, other):
        """Magic | method, return MultiplexForecaster.

        Implemented for ``other`` being either a MultiplexForecaster or a forecaster.

        Parameters
        ----------
        other: ``sktime`` forecaster or sktime MultiplexForecaster

        Returns
        -------
        MultiplexForecaster object
        """
        from sktime.forecasting.compose import MultiplexForecaster

        if isinstance(other, MultiplexForecaster) or isinstance(other, BaseForecaster):
            multiplex_self = MultiplexForecaster([self])
            return multiplex_self | other
        else:
            return NotImplemented

    def __getitem__(self, key):
        """Magic [...] method, return forecaster with subsetted data.

        First index does subsetting of exogenous input data.
        Second index does subsetting of the forecast (but not of endogeneous data).

        Keys must be valid inputs for ``columns`` in ``ColumnSelect``.

        Parameters
        ----------
        key: valid input for ``columns`` in ``ColumnSelect``, or pair thereof
            keys can also be a :-slice, in which case it is considered as not passed

        Returns
        -------
        the following composite pipeline object:
            ColumnSelect(columns1) ** self * ColumnSelect(columns2)
            where ``columns1`` is first or only item in ``key``, and ``columns2`` is the
            last
            if only one item is passed in ``key``, only ``columns1`` is applied to input
        """
        from sktime.transformations.subset import ColumnSelect

        def is_noneslice(obj):
            res = isinstance(obj, slice)
            res = res and obj.start is None and obj.stop is None and obj.step is None
            return res

        if isinstance(key, tuple):
            if not len(key) == 2:
                raise ValueError(
                    "there should be one or two keys when calling [] or getitem, "
                    "of a forecaster, "
                    "e.g., mytrafo[key], or mytrafo[key1, key2]. "
                    f"But {self.__class__.__name__} instance got tuple"
                    f" with {len(key)} keys."
                )
            columns1 = key[0]
            columns2 = key[1]
            if is_noneslice(columns1) and is_noneslice(columns2):
                return self
            elif is_noneslice(columns2):
                return ColumnSelect(columns1) ** self
            elif is_noneslice(columns1):
                return self * ColumnSelect(columns2)
            else:
                return ColumnSelect(columns1) ** self * ColumnSelect(columns2)
        else:
            return ColumnSelect(key) ** self

    @property
    def is_fitted(self):
        """Whether ``fit`` has been called.

        Checks if the estimator state is "fitted". Returns True only after
        a successful call to ``fit()``, not after ``pretrain()``.

        Returns
        -------
        bool
            True if the estimator has been fitted, False otherwise.
        """
        return self.state == "fitted"

    def fit(self, y, X=None, fh=None):
        """Fit forecaster to training data.

        State change:
            Changes state to "fitted".

        Writes to self:

            * Sets fitted model attributes ending in "_", fitted attributes are
              inspectable via ``get_fitted_params``.
            * Sets ``self.is_fitted`` flag to ``True``.
            * Sets ``self.cutoff`` to last index seen in ``y``.
            * Stores ``fh`` to ``self.fh`` if ``fh`` is passed.

        Parameters
        ----------
        y : time series in ``sktime`` compatible data container format.
            Time series to which to fit the forecaster.

            Individual data formats in ``sktime`` are so-called :term:`mtype`
            specifications, each mtype implements an abstract :term:`scitype`.

            * ``Series`` scitype = individual time series, vanilla forecasting.
              ``pd.DataFrame``, ``pd.Series``, or ``np.ndarray`` (1D or 2D)

            * ``Panel`` scitype = collection of time series, global/panel forecasting.
              ``pd.DataFrame`` with 2-level row ``MultiIndex`` ``(instance, time)``,
              ``3D np.ndarray`` ``(instance, variable, time)``,
              ``list`` of ``Series`` typed ``pd.DataFrame``

            * ``Hierarchical`` scitype = hierarchical collection, for
              hierarchical forecasting. ``pd.DataFrame`` with 3 or more level row
              ``MultiIndex`` ``(hierarchy_1, ..., hierarchy_n, time)``

            For further details on data format, see glossary on :term:`mtype`.
            For usage, see forecasting tutorial ``examples/01_forecasting.ipynb``

        fh : int, list, pd.Index coercible, or ``ForecastingHorizon``, default=None
            The forecasting horizon encoding the time stamps to forecast at.
            If ``self.get_tag("requires-fh-in-fit")`` is ``True``,
            must be passed in ``fit``, not optional. Otherwise optional and can be
            passed in ``predict`` and predict-like methods.

            * if ``fh`` is positive ``int``, it is interpreted as "forecast all periods
              between 1 and ``fh`` periods ahead", i.e., the end of a contiguous
              relative horizon from 1 to ``fh``.
            * if ``fh`` is array-like of ``int`` or, it is interpreted as
              "forecast all periods specified in the array",
              i.e., a relative horizon from the values in the array.
            * if ``fh`` is a non-positive integer, it is interpreted as
              "forecast the in-sample period", i.e., the relative horizon ``fh``.
            * if ``fh`` is of type ``pd.Index``, it is interpreted as an absolute
              horizon, as "forecast exactly the time points specified in the ``fh``".

            If ``fh`` is not None and not of type ``ForecastingHorizon``,
            it is coerced to ``ForecastingHorizon`` internally (via ``_check_fh``).
            Relative horizons result in ``ForecastingHorizon(fh, is_relative=True)``,
            and absolute horizons in ``ForecastingHorizon(fh, is_relative=False)``.

        X : time series in ``sktime`` compatible format, optional (default=None).
            Exogeneous time series to fit the model to.
            Should be of same :term:`scitype` (``Series``, ``Panel``,
            or ``Hierarchical``) as ``y``.
            If ``self.get_tag("X-y-must-have-same-index")``,
            ``X.index`` must contain ``y.index``.

        Returns
        -------
        self : Reference to self.
        """
        _check_estimator_deps(self)

        # check y is not None
        if y is None:
            cls_name = self.__class__.__name__
            raise AssertionError(
                f"Error in {cls_name}.fit: y cannot be None, but found None"
            )

        # skip reset on the first fit after pretrain; on refit, discard
        # task-specific fitted state while retaining pretrained state
        if not self._state == "pretrained":
            self._reset_at("pretrained")

        # check and convert X/y
        X_inner, y_inner, X_schema, y_schema = self._check_X_y(X=X, y=y)

        # update cutoff from y (subclasses may also pool data here, e.g. streams)
        # if remember_data is True, update internal X/y also
        self._update_y_X(y_inner, X_inner)
        self._set_fitted_instance_index(y_inner, y_schema)

        # check forecasting horizon and coerce to ForecastingHorizon object
        fh = self._check_fh(fh)
        self._resolve_fh_instances(fh)
        inner_fh = self._strip_fh_instances(fh)

        # checks and conversions complete, pass to inner fit
        #####################################################
        vectorization_needed = y_schema is not None
        self._is_vectorized = vectorization_needed
        # we call the ordinary _fit if no looping/vectorization needed
        if not vectorization_needed:
            self._fit(y=y_inner, X=X_inner, fh=inner_fh)
        else:
            # otherwise we call the vectorized version of fit
            self._vectorize(
                "fit",
                y=(y_inner, y_schema),
                X=(X_inner, X_schema),
                fh=inner_fh,
            )

        # this should happen last
        self._state = "fitted"

        return self

    def predict(self, fh=None, X=None):
        """Forecast time series at future horizon.

        State required:
            Requires state to be "fitted", i.e., ``self.is_fitted=True``.

        Accesses in self:

            * Fitted model attributes ending in "_".
            * ``self.cutoff``, ``self.is_fitted``

        Writes to self:
            Stores ``fh`` to ``self.fh`` if ``fh`` is passed and has not been passed
            previously.

        Parameters
        ----------
        fh : int, list, pd.Index coercible, or ``ForecastingHorizon``, default=None
            The forecasting horizon encoding the time stamps to forecast at.
            Should not be passed if has already been passed in ``fit``.
            If ``fh`` has not been passed in ``fit``, must be passed, not optional.

            * if ``fh`` is positive ``int``, it is interpreted as "forecast all periods
              between 1 and ``fh`` periods ahead", i.e., the end of a contiguous
              relative horizon from 1 to ``fh``.
            * if ``fh`` is array-like of ``int`` or, it is interpreted as
              "forecast all periods specified in the array",
              i.e., a relative horizon from the values in the array.
            * if ``fh`` is a non-positive integer, it is interpreted as
              "forecast the in-sample period", i.e., the relative horizon ``fh``.
            * if ``fh`` is of type ``pd.Index``, it is interpreted as an absolute
              horizon, as "forecast exactly the time points specified in the ``fh``".

            If ``fh`` is not None and not of type ``ForecastingHorizon``,
            it is coerced to ``ForecastingHorizon`` internally (via ``_check_fh``).
            Relative horizons result in ``ForecastingHorizon(fh, is_relative=True)``,
            and absolute horizons in ``ForecastingHorizon(fh, is_relative=False)``.

        X : time series in ``sktime`` compatible format, optional (default=None)
            Exogeneous time series to use in prediction.
            Should be of same scitype (``Series``, ``Panel``, or ``Hierarchical``)
            as ``y`` in ``fit``.
            If ``self.get_tag("X-y-must-have-same-index")``,
            ``X.index`` must contain ``fh`` index reference.

        Returns
        -------
        y_pred : time series in sktime compatible data container format
            Point forecasts at ``fh``, with same index as ``fh``.
            ``y_pred`` has same type as the ``y`` that has been passed most recently:
            ``Series``, ``Panel``, ``Hierarchical`` scitype, same format (see above)
        """
        # handle inputs
        self.check_is_fitted()

        # input check and conversion for X
        X_inner, X_schema = self._check_X(X=X)

        # check fh and coerce to ForecastingHorizon, if not already passed in fit
        fh = self._check_fh(fh)

        y_pred = self._dispatch_predict_method(
            "predict", fh=fh, X_inner=X_inner, X_schema=X_schema
        )

        # convert to output mtype, identical with last y mtype seen
        y_out = convert_to(
            y_pred,
            self._y_metadata["mtype"],
            store=self._converter_store_y,
            store_behaviour="freeze",
        )

        return y_out

    def fit_predict(self, y, X=None, fh=None, X_pred=None):
        """Fit and forecast time series at future horizon.

        Same as ``fit(y, X, fh).predict(X_pred)``.
        If ``X_pred`` is not passed, same as
        ``fit(y, fh, X).predict(X)``.

        State change:
            Changes state to "fitted".

        Writes to self:

            * Sets fitted model attributes ending in "_", fitted attributes are
              inspectable via ``get_fitted_params``.
            * Sets ``self.is_fitted`` flag to ``True``.
            * Sets ``self.cutoff`` to last index seen in ``y``.
            * Stores ``fh`` to ``self.fh``.

        Parameters
        ----------
        y : time series in sktime compatible data container format
            Time series to which to fit the forecaster.

            Individual data formats in ``sktime`` are so-called :term:`mtype`
            specifications, each mtype implements an abstract :term:`scitype`.

            * ``Series`` scitype = individual time series, vanilla forecasting.
              ``pd.DataFrame``, ``pd.Series``, or ``np.ndarray`` (1D or 2D)

            * ``Panel`` scitype = collection of time series, global/panel forecasting.
              ``pd.DataFrame`` with 2-level row ``MultiIndex`` ``(instance, time)``,
              ``3D np.ndarray`` ``(instance, variable, time)``,
              ``list`` of ``Series`` typed ``pd.DataFrame``

            * ``Hierarchical`` scitype = hierarchical collection, for
              hierarchical forecasting. ``pd.DataFrame`` with 3 or more level row
              ``MultiIndex`` ``(hierarchy_1, ..., hierarchy_n, time)``

            For further details on data format, see glossary on :term:`mtype`.
            For usage, see forecasting tutorial ``examples/01_forecasting.ipynb``

        fh : int, list, pd.Index coercible, or ``ForecastingHorizon``, default=None
            The forecasting horizon encoding the time stamps to forecast at.

            * if ``fh`` is positive ``int``, it is interpreted as "forecast all periods
              between 1 and ``fh`` periods ahead", i.e., the end of a contiguous
              relative horizon from 1 to ``fh``.
            * if ``fh`` is array-like of ``int`` or, it is interpreted as
              "forecast all periods specified in the array",
              i.e., a relative horizon from the values in the array.
            * if ``fh`` is a non-positive integer, it is interpreted as
              "forecast the in-sample period", i.e., the relative horizon ``fh``.
            * if ``fh`` is of type ``pd.Index``, it is interpreted as an absolute
              horizon, as "forecast exactly the time points specified in the ``fh``".

            If ``fh`` is not None and not of type ``ForecastingHorizon``,
            it is coerced to ``ForecastingHorizon`` internally (via ``_check_fh``).
            Relative horizons result in ``ForecastingHorizon(fh, is_relative=True)``,
            and absolute horizons in ``ForecastingHorizon(fh, is_relative=False)``.

        X : time series in ``sktime`` compatible format, optional (default=None).
            Exogeneous time series to fit the model to.
            Should be of same :term:`scitype` (``Series``, ``Panel``,
            or ``Hierarchical``) as ``y``.
            If ``self.get_tag("X-y-must-have-same-index")``,
            ``X.index`` must contain ``y.index``.

        X_pred : time series in sktime compatible format, optional (default=None)
            Exogeneous time series to use in prediction.
            If passed, will be used in predict instead of X.
            Should be of same scitype (``Series``, ``Panel``, or ``Hierarchical``)
            as ``y`` in ``fit``.
            If ``self.get_tag("X-y-must-have-same-index")``,
            ``X.index`` must contain ``fh`` index reference.

        Returns
        -------
        y_pred : time series in sktime compatible data container format
            Point forecasts at ``fh``, with same index as ``fh``.
            ``y_pred`` has same type as the ``y`` that has been passed most recently:
            ``Series``, ``Panel``, ``Hierarchical`` scitype, same format (see above)
        """
        # if X_pred is passed, run fit/predict with different X
        if X_pred is not None:
            return self.fit(y=y, X=X, fh=fh).predict(X=X_pred)
        # otherwise, we use the same X for fit and predict
        # below code carries out conversion and checks for X only once

        # if fit is called, fitted state is re-set
        self._is_fitted = False

        # check and convert X/y
        X_inner, y_inner, X_schema, y_schema = self._check_X_y(X=X, y=y)

        # update cutoff from y (subclasses may also pool data here, e.g. streams)
        # if remember_data is True, update internal X/y also
        self._update_y_X(y_inner, X_inner)
        self._set_fitted_instance_index(y_inner, y_schema)

        # check fh and coerce to ForecastingHorizon
        fh = self._check_fh(fh)
        self._resolve_fh_instances(fh)
        inner_fh = self._strip_fh_instances(fh)

        # apply fit and then predict
        vectorization_needed = y_schema is not None
        self._is_vectorized = vectorization_needed
        # we call the ordinary _fit if no looping/vectorization needed
        if not vectorization_needed:
            self._y_schema = None
            self._fit(y=y_inner, X=X_inner, fh=inner_fh)
        else:
            # otherwise we call the vectorized version of fit
            self._vectorize(
                "fit",
                y=(y_inner, y_schema),
                X=(X_inner, X_schema),
                fh=inner_fh,
            )

        self._state = "fitted"
        # public predict reconverts X; pass original so schema-only wrappers
        # are not fed back into _check_X
        return self.predict(fh=fh, X=X)

    def predict_quantiles(self, fh=None, X=None, alpha=None):
        """Compute/return quantile forecasts.

        If ``alpha`` is iterable, multiple quantiles will be calculated.

        State required:
            Requires state to be "fitted", i.e., ``self.is_fitted=True``.

        Accesses in self:

            * Fitted model attributes ending in "_".
            * ``self.cutoff``, ``self.is_fitted``

        Writes to self:
            Stores ``fh`` to ``self.fh`` if ``fh`` is passed and has not been passed
            previously.

        Parameters
        ----------
        fh : int, list, pd.Index coercible, or ``ForecastingHorizon``, default=None
            The forecasting horizon encoding the time stamps to forecast at.
            Should not be passed if has already been passed in ``fit``.
            If ``fh`` has not been passed in ``fit``, must be passed, not optional.

            * if ``fh`` is positive ``int``, it is interpreted as "forecast all periods
              between 1 and ``fh`` periods ahead", i.e., the end of a contiguous
              relative horizon from 1 to ``fh``.
            * if ``fh`` is array-like of ``int`` or, it is interpreted as
              "forecast all periods specified in the array",
              i.e., a relative horizon from the values in the array.
            * if ``fh`` is a non-positive integer, it is interpreted as
              "forecast the in-sample period", i.e., the relative horizon ``fh``.
            * if ``fh`` is of type ``pd.Index``, it is interpreted as an absolute
              horizon, as "forecast exactly the time points specified in the ``fh``".

            If ``fh`` is not None and not of type ``ForecastingHorizon``,
            it is coerced to ``ForecastingHorizon`` internally (via ``_check_fh``).
            Relative horizons result in ``ForecastingHorizon(fh, is_relative=True)``,
            and absolute horizons in ``ForecastingHorizon(fh, is_relative=False)``.

        X : time series in ``sktime`` compatible format, optional (default=None)
            Exogeneous time series to use in prediction.
            Should be of same scitype (``Series``, ``Panel``, or ``Hierarchical``)
            as ``y`` in ``fit``.
            If ``self.get_tag("X-y-must-have-same-index")``,
            ``X.index`` must contain ``fh`` index reference.

        alpha : float or list of float of unique values, optional (default=[0.05, 0.95])
            A probability or list of, at which quantile forecasts are computed.

        Returns
        -------
        quantiles : pd.DataFrame
            Quantile forecasts, with columns and rows as follows:

            * Column has multi-index: first level is variable name from y in fit,
              second level being the values of alpha passed to the function.
            * Row index is fh, with additional (upper) levels equal to instance levels,
              from y seen in fit, if y seen in fit was Panel or Hierarchical.
            * Entries are quantile forecasts, for var in col index,
              at quantile probability in second col index, for the row index.
        """
        if not self.get_tag("capability:pred_int"):
            raise NotImplementedError(
                f"{self.__class__.__name__} does not have the capability to return "
                "quantile predictions. If you "
                "think this estimator should have the capability, please open "
                "an issue on sktime."
            )
        self.check_is_fitted()

        # input checks and conversions

        # check fh and coerce to ForecastingHorizon, if not already passed in fit
        fh = self._check_fh(fh, pred_int=True)

        # default alpha
        if alpha is None:
            alpha = [0.05, 0.95]
        # check alpha and coerce to list
        alpha = check_alpha(alpha, name="alpha")

        # input check and conversion for X
        X_inner, X_schema = self._check_X(X=X)

        return self._dispatch_predict_method(
            "predict_quantiles",
            fh=fh,
            X_inner=X_inner,
            X_schema=X_schema,
            alpha=alpha,
        )

    def predict_interval(self, fh=None, X=None, coverage=0.90):
        """Compute/return prediction interval forecasts.

        If ``coverage`` is iterable, multiple intervals will be calculated.

        State required:
            Requires state to be "fitted", i.e., ``self.is_fitted=True``.

        Accesses in self:

            * Fitted model attributes ending in "_".
            * ``self.cutoff``, ``self.is_fitted``

        Writes to self:
            Stores ``fh`` to ``self.fh`` if ``fh`` is passed and has not been passed
            previously.

        Parameters
        ----------
        fh : int, list, pd.Index coercible, or ``ForecastingHorizon``, default=None
            The forecasting horizon encoding the time stamps to forecast at.
            Should not be passed if has already been passed in ``fit``.
            If ``fh`` has not been passed in ``fit``, must be passed, not optional.

            * if ``fh`` is positive ``int``, it is interpreted as "forecast all periods
              between 1 and ``fh`` periods ahead", i.e., the end of a contiguous
              relative horizon from 1 to ``fh``.
            * if ``fh`` is array-like of ``int`` or, it is interpreted as
              "forecast all periods specified in the array",
              i.e., a relative horizon from the values in the array.
            * if ``fh`` is a non-positive integer, it is interpreted as
              "forecast the in-sample period", i.e., the relative horizon ``fh``.
            * if ``fh`` is of type ``pd.Index``, it is interpreted as an absolute
              horizon, as "forecast exactly the time points specified in the ``fh``".

            If ``fh`` is not None and not of type ``ForecastingHorizon``,
            it is coerced to ``ForecastingHorizon`` internally (via ``_check_fh``).
            Relative horizons result in ``ForecastingHorizon(fh, is_relative=True)``,
            and absolute horizons in ``ForecastingHorizon(fh, is_relative=False)``.

        X : time series in ``sktime`` compatible format, optional (default=None)
            Exogeneous time series to use in prediction.
            Should be of same scitype (``Series``, ``Panel``, or ``Hierarchical``)
            as ``y`` in ``fit``.
            If ``self.get_tag("X-y-must-have-same-index")``,
            ``X.index`` must contain ``fh`` index reference.

        coverage : float or list of float of unique values, optional (default=0.90)
           nominal coverage(s) of predictive interval(s)

        Returns
        -------
        pred_int : pd.DataFrame
            Prediction interval forecasts, with columns and rows as follows:

            * Column has multi-index: first level is variable name from y in fit,
              second level coverage fractions for which intervals were computed.
              in the same order as in input ``coverage``.
              Third level is string "lower" or "upper", for lower/upper interval end.
            * Row index is fh, with additional (upper) levels equal to instance levels,
              from y seen in fit, if y seen in fit was Panel or Hierarchical.
            * Entries are forecasts of lower/upper interval end,
              for var in col index, at nominal coverage in second col index,
              lower/upper depending on third col index, for the row index.
              Upper/lower interval end forecasts are equivalent to
              quantile forecasts at alpha = 0.5 - c/2, 0.5 + c/2 for c in coverage.
        """
        if not self.get_tag("capability:pred_int"):
            raise NotImplementedError(
                f"{self.__class__.__name__} does not have the capability to return "
                "prediction intervals. If you "
                "think this estimator should have the capability, please open "
                "an issue on sktime."
            )
        self.check_is_fitted()

        # input checks and conversions

        # check fh and coerce to ForecastingHorizon, if not already passed in fit
        fh = self._check_fh(fh, pred_int=True)

        # check alpha and coerce to list
        coverage = check_alpha(coverage, name="coverage")

        # check and convert X
        X_inner, X_schema = self._check_X(X=X)

        return self._dispatch_predict_method(
            "predict_interval",
            fh=fh,
            X_inner=X_inner,
            X_schema=X_schema,
            coverage=coverage,
        )

    def predict_var(self, fh=None, X=None, cov=False):
        """Compute/return variance forecasts.

        State required:
            Requires state to be "fitted", i.e., ``self.is_fitted=True``.

        Accesses in self:

            * Fitted model attributes ending in "_".
            * ``self.cutoff``, ``self.is_fitted``

        Writes to self:
            Stores ``fh`` to ``self.fh`` if ``fh`` is passed and has not been passed
            previously.

        Parameters
        ----------
        fh : int, list, pd.Index coercible, or ``ForecastingHorizon``, default=None
            The forecasting horizon encoding the time stamps to forecast at.
            Should not be passed if has already been passed in ``fit``.
            If ``fh`` has not been passed in ``fit``, must be passed, not optional.

            * if ``fh`` is positive ``int``, it is interpreted as "forecast all periods
              between 1 and ``fh`` periods ahead", i.e., the end of a contiguous
              relative horizon from 1 to ``fh``.
            * if ``fh`` is array-like of ``int`` or, it is interpreted as
              "forecast all periods specified in the array",
              i.e., a relative horizon from the values in the array.
            * if ``fh`` is a non-positive integer, it is interpreted as
              "forecast the in-sample period", i.e., the relative horizon ``fh``.
            * if ``fh`` is of type ``pd.Index``, it is interpreted as an absolute
              horizon, as "forecast exactly the time points specified in the ``fh``".

            If ``fh`` is not None and not of type ``ForecastingHorizon``,
            it is coerced to ``ForecastingHorizon`` internally (via ``_check_fh``).
            Relative horizons result in ``ForecastingHorizon(fh, is_relative=True)``,
            and absolute horizons in ``ForecastingHorizon(fh, is_relative=False)``.

        X : time series in ``sktime`` compatible format, optional (default=None)
            Exogeneous time series to use in prediction.
            Should be of same scitype (``Series``, ``Panel``, or ``Hierarchical``)
            as ``y`` in ``fit``.
            If ``self.get_tag("X-y-must-have-same-index")``,
            ``X.index`` must contain ``fh`` index reference.

        cov : bool, optional (default=False)
            currently unused, present for downwards compatibility and future extension

        Returns
        -------
        pred_var : pd.DataFrame, format dependent on ``cov`` variable
            Variance forecasts, with columns and rows as follows:

            * Column names are exactly those of ``y`` passed in ``fit``/``update``.
              For nameless formats, column index will be a RangeIndex.
            * Row index is fh, with additional levels equal to instance levels,
              from y seen in fit, if y seen in fit was Panel or Hierarchical.
            * Entries are variance forecasts, for var in col index.

            A variance forecast for given variable and fh index is a predicted
            marginal variance for that variable and index, given observed data.
        """
        if not self.get_tag("capability:pred_int"):
            raise NotImplementedError(
                f"{self.__class__.__name__} does not have the capability to return "
                "variance predictions. If you "
                "think this estimator should have the capability, please open "
                "an issue on sktime."
            )
        self.check_is_fitted()

        # input checks and conversions

        # check fh and coerce to ForecastingHorizon, if not already passed in fit
        fh = self._check_fh(fh, pred_int=True)

        # check and convert X
        X_inner, X_schema = self._check_X(X=X)

        return self._dispatch_predict_method(
            "predict_var",
            fh=fh,
            X_inner=X_inner,
            X_schema=X_schema,
            cov=cov,
        )

    def predict_proba(self, fh=None, X=None, marginal=True):
        """Compute/return fully probabilistic forecasts.

        Note:

        * currently only implemented for Series (non-panel, non-hierarchical) y.
        * requires ``skpro`` installed for the distribution objects returned.

        State required:
            Requires state to be "fitted", i.e., ``self.is_fitted=True``.

        Accesses in self:

            * Fitted model attributes ending in "_".
            * ``self.cutoff``, ``self.is_fitted``

        Writes to self:
            Stores ``fh`` to ``self.fh`` if ``fh`` is passed and has not been passed
            previously.

        Parameters
        ----------
        fh : int, list, pd.Index coercible, or ``ForecastingHorizon``, default=None
            The forecasting horizon encoding the time stamps to forecast at.
            Should not be passed if has already been passed in ``fit``.
            If ``fh`` has not been passed in ``fit``, must be passed, not optional.

            * if ``fh`` is positive ``int``, it is interpreted as "forecast all periods
              between 1 and ``fh`` periods ahead", i.e., the end of a contiguous
              relative horizon from 1 to ``fh``.
            * if ``fh`` is array-like of ``int`` or, it is interpreted as
              "forecast all periods specified in the array",
              i.e., a relative horizon from the values in the array.
            * if ``fh`` is a non-positive integer, it is interpreted as
              "forecast the in-sample period", i.e., the relative horizon ``fh``.
            * if ``fh`` is of type ``pd.Index``, it is interpreted as an absolute
              horizon, as "forecast exactly the time points specified in the ``fh``".

            If ``fh`` is not None and not of type ``ForecastingHorizon``,
            it is coerced to ``ForecastingHorizon`` internally (via ``_check_fh``).
            Relative horizons result in ``ForecastingHorizon(fh, is_relative=True)``,
            and absolute horizons in ``ForecastingHorizon(fh, is_relative=False)``.

        X : time series in ``sktime`` compatible format, optional (default=None)
            Exogeneous time series to use in prediction.
            Should be of same scitype (``Series``, ``Panel``, or ``Hierarchical``)
            as ``y`` in ``fit``.
            If ``self.get_tag("X-y-must-have-same-index")``,
            ``X.index`` must contain ``fh`` index reference.

        marginal : bool, optional (default=True)
            whether returned distribution is marginal by time index

        Returns
        -------
        pred_dist : skpro BaseDistribution
            predictive distribution
            if marginal=True, will be marginal distribution by time point
            if marginal=False and implemented by method, will be joint
        """
        if not self.get_tag("capability:pred_int"):
            raise NotImplementedError(
                f"{self.__class__.__name__} does not have the capability to return "
                "fully probabilistic predictions. If you "
                "think this estimator should have the capability, please open "
                "an issue on sktime."
            )
        self.check_is_fitted()

        if hasattr(self, "_is_vectorized") and self._is_vectorized:
            raise NotImplementedError(
                "automated vectorization for predict_proba is not implemented"
            )

        # predict_proba requires skpro to provide the distribution object returns
        # "silent" exception for user convenience is Normal distribution,
        # which has a minimal implementation living in sktime
        # this is not signposted to users though, to avoid too high reliance
        msg = (
            "Forecasters' predict_proba requires "
            "skpro to be present in the python environment, "
            "for distribution objects to represent distributional forecasts. "
            "To silence this message, ensure skpro is installed in the environment "
            "when calling forecasters' predict_proba."
        )
        non_default_pred_proba = self._has_implementation_of("_predict_proba")
        skpro_present = _check_soft_dependencies("skpro", severity="none")

        if not non_default_pred_proba and not skpro_present:
            warn(msg, obj=self, stacklevel=2)

        # input checks and conversions

        # check fh and coerce to ForecastingHorizon, if not already passed in fit
        fh = self._check_fh(fh, pred_int=True)
        matched_instances = self._resolve_fh_instances(fh)

        # check and convert X
        X_inner, _ = self._check_X(X=X)
        X_checked = self._validate_global_X_for_instances(X_inner, matched_instances)
        inner_fh = self._strip_fh_instances(fh)

        # pass to inner _predict_proba
        prev_fh = self._fh
        try:  # try/except for handling notification about missing skpro softdep
            pred_dist = self._predict_proba(fh=inner_fh, X=X_checked, marginal=marginal)
        except ImportError as e:
            if non_default_pred_proba and not skpro_present:
                raise ImportError(msg)
            else:
                raise e
        finally:
            self._fh = prev_fh

        return self._filter_dist_by_instances(pred_dist, matched_instances)

    def pretrain(self, y, X=None, fh=None):
        """Pre-train forecaster on panel (global) data.

        Pre-trains the forecaster by learning shared patterns from multiple
        time series (panel or hierarchical data). After pretraining, the
        forecaster can be fine-tuned on a specific series via ``fit``,
        which preserves the pretrained weights instead of resetting them.

        Only forecasters with the ``capability:pretrain`` tag set to ``True``
        implement meaningful pretraining logic. For all other forecasters,
        ``pretrain`` is a no-op that still transitions the state.

        If called when the forecaster is already in the ``"pretrained"`` or
        ``"fitted"`` state, the internal ``_pretrain_update`` method is called
        instead, enabling incremental pretraining on additional data batches.

        State change:
            Changes ``state`` from ``"new"`` to ``"pretrained"``.

        Writes to self:

            * Sets pretrained model attributes ending in ``"_"``.
              These are inspectable via ``get_pretrained_params``.
            * Sets ``self.state`` to ``"pretrained"``.
            * Sets ``self._pretrained_attrs`` to list of pretrained attribute
              names (as strings).

        Parameters
        ----------
        y : pd.DataFrame with MultiIndex, or other Panel/Hierarchical mtype
            Panel or hierarchical time series data to pretrain on.
            Must contain multiple time series instances (not a single series).
            For ``pd-multiindex`` mtype, the index should have levels
            ``(instance, timepoint)``.

        X : pd.DataFrame, optional (default=None)
            Exogenous time series, if supported by the forecaster.

        fh : int, list, pd.Index coercible, ForecastingHorizon, or None (default=None)
            Forecasting horizon. For pretraining, not required by all forecasters.

            * In general, need not be identical with the forecasting horizon ``fh``
              used later during fitting, but may need to be.
            * For neural network based forecasters, may also need to match the
              network's output dimension (e.g., ``pred_len``).

            For such additional requirements, refer to the specific forecaster's
            class documentation.

        Returns
        -------
        self : reference to self

        Raises
        ------
        TypeError
            If ``y`` is a single Series instead of Panel/Hierarchical data.
        TypeError
            If the forecaster does not natively support the input data
            and would require vectorization (not supported for pretraining).

        See Also
        --------
        fit : Fit forecaster to a single series (fine-tunes after pretraining).
        get_pretrained_params : Retrieve parameters set during pretraining.
        state : Current state of the forecaster.

        Examples
        --------
        >>> from sktime.forecasting.dummy_global import DummyGlobalForecaster
        >>> from sktime.utils._testing.hierarchical import _make_hierarchical
        >>> y_panel = _make_hierarchical(
        ...     hierarchy_levels=(3,), min_timepoints=12, max_timepoints=12
        ... )
        >>> forecaster = DummyGlobalForecaster()
        >>> forecaster.pretrain(y_panel)
        DummyGlobalForecaster()
        >>> forecaster.state
        'pretrained'
        """
        _check_estimator_deps(self)

        if check_is_scitype(y, "Series"):
            raise TypeError(
                f"{type(self).__name__}.pretrain requires Panel or Hierarchical data "
                "(multiple time series instances), but a single Series was passed. "
                "Use fit() for fitting on a single series, or pass panel data "
                "(e.g., pd.DataFrame with MultiIndex) to pretrain()."
            )

        # pretrain always requires panel data, independent of what fit/predict
        # support via y_inner_mtype. Pass expanded mtypes directly to _check_X_y
        # to decouple pretrain's data requirements from the tag.
        _PRETRAIN_MTYPES = ["pd-multiindex", "pd_multiindex_hier"]
        orig_y_mtypes = _coerce_to_list(self.get_tag("y_inner_mtype"))
        pretrain_y_mtypes = list(set(orig_y_mtypes + _PRETRAIN_MTYPES))

        # pretrain accepts multivariate panel data even for univariate forecasters,
        # because _pretrain can split columns into separate univariate series.
        # Pass multivariate=True to prevent column vectorization.
        X_inner, y_inner, X_schema, y_schema = self._check_X_y(
            X=X, y=y, y_inner_mtype=pretrain_y_mtypes, multivariate=True
        )

        # pretrain does not support vectorization - global learning requires
        # the forecaster to handle panel data directly
        if y_schema is not None:
            raise TypeError(
                f"{type(self).__name__}.pretrain does not support automatic "
                "vectorization. Pretraining requires global learning across all "
                "instances, so the forecaster must natively support the input data."
            )

        # Convert fh to ForecastingHorizon if needed
        _fh = fh
        if fh is not None and not isinstance(fh, ForecastingHorizon):
            _fh = ForecastingHorizon(fh)

        return self._pretrain_and_track(y=y_inner, X=X_inner, fh=_fh)

    def update(self, y, X=None, update_params=True):
        """Update cutoff value and, optionally, fitted parameters.

        If no estimator-specific update method has been implemented,
        default fall-back is as follows:

            * ``update_params=True``: fitting to all observed data so far
            * ``update_params=False``: updates cutoff and remembers data only

        State required:
            Requires state to be "fitted", i.e., ``self.is_fitted=True``.

        Accesses in self:

            * Fitted model attributes ending in "_".
            * ``self.cutoff``, ``self.is_fitted``

        Writes to self:

            * Updates ``self.cutoff`` to latest index seen in ``y``.
            * If ``update_params=True``, updates fitted model attributes ending in "_".

        Parameters
        ----------
        y : time series in ``sktime`` compatible data container format.
            Time series with which to update the forecaster.

            Individual data formats in ``sktime`` are so-called :term:`mtype`
            specifications, each mtype implements an abstract :term:`scitype`.

            * ``Series`` scitype = individual time series, vanilla forecasting.
              ``pd.DataFrame``, ``pd.Series``, or ``np.ndarray`` (1D or 2D)

            * ``Panel`` scitype = collection of time series, global/panel forecasting.
              ``pd.DataFrame`` with 2-level row ``MultiIndex`` ``(instance, time)``,
              ``3D np.ndarray`` ``(instance, variable, time)``,
              ``list`` of ``Series`` typed ``pd.DataFrame``

            * ``Hierarchical`` scitype = hierarchical collection, for
              hierarchical forecasting. ``pd.DataFrame`` with 3 or more level row
              ``MultiIndex`` ``(hierarchy_1, ..., hierarchy_n, time)``

            For further details on data format, see glossary on :term:`mtype`.
            For usage, see forecasting tutorial ``examples/01_forecasting.ipynb``

        X : time series in ``sktime`` compatible format, optional (default=None).
            Exogeneous time series to update the model fit with
            Should be of same :term:`scitype` (``Series``, ``Panel``,
            or ``Hierarchical``) as ``y``.
            If ``self.get_tag("X-y-must-have-same-index")``,
            ``X.index`` must contain ``y.index``.

        update_params : bool, optional (default=True)
            whether model parameters should be updated.
            If ``False``, only the cutoff is updated, model parameters
            (e.g., coefficients) are not updated.

        Returns
        -------
        self : reference to self
        """
        self.check_is_fitted()

        if y is None or (hasattr(y, "__len__") and len(y) == 0):
            warn(
                f"empty y passed to update of {self}, no update was carried out",
                obj=self,
            )
            return self

        # input checks and minor coercions on X, y
        X_inner, y_inner, X_schema, y_schema = self._check_X_y(X=X, y=y)

        # update cutoff from y (subclasses may also pool data here, e.g. streams)
        # if remember_data is True, update internal X/y also
        self._update_y_X(y_inner, X_inner)

        # checks and conversions complete, pass to inner fit
        if not self._is_vectorized:
            self._update(y=y_inner, X=X_inner, update_params=update_params)
        else:
            self._vectorize(
                "update",
                y=(y_inner, y_schema),
                X=(X_inner, X_schema),
                update_params=update_params,
            )

        return self

    def update_predict(
        self,
        y,
        cv=None,
        X=None,
        update_params=True,
        reset_forecaster=True,
    ):
        """Make predictions and update model iteratively over the test set.

        Shorthand to carry out chain of multiple ``update`` / ``predict``
        executions, with data playback based on temporal splitter ``cv``.

        Same as the following (if only ``y``, ``cv`` are non-default):

        1. ``self.update(y=cv.split_series(y)[0][0])``
        2. remember ``self.predict()`` (return later in single batch)
        3. ``self.update(y=cv.split_series(y)[1][0])``
        4. remember ``self.predict()`` (return later in single batch)
        5. etc
        6. return all remembered predictions

        If no estimator-specific update method has been implemented,
        default fall-back is as follows:

            * ``update_params=True``: fitting to all observed data so far
            * ``update_params=False``: updates cutoff and remembers data only

        State required:
            Requires state to be "fitted", i.e., ``self.is_fitted=True``.

        Accesses in self:

            * Fitted model attributes ending in "_".
            * ``self.cutoff``, ``self.is_fitted``

        Writes to self (unless ``reset_forecaster=True``):
            * Updates ``self.cutoff`` to latest index seen in ``y``.
            * If ``update_params=True``, updates fitted model attributes ending in "_".

        Does not update state if ``reset_forecaster=True``.

        Parameters
        ----------
        y : time series in ``sktime`` compatible data container format.
            Time series with which to update the forecaster.

            Individual data formats in ``sktime`` are so-called :term:`mtype`
            specifications, each mtype implements an abstract :term:`scitype`.

            * ``Series`` scitype = individual time series, vanilla forecasting.
              ``pd.DataFrame``, ``pd.Series``, or ``np.ndarray`` (1D or 2D)

            * ``Panel`` scitype = collection of time series, global/panel forecasting.
              ``pd.DataFrame`` with 2-level row ``MultiIndex`` ``(instance, time)``,
              ``3D np.ndarray`` ``(instance, variable, time)``,
              ``list`` of ``Series`` typed ``pd.DataFrame``

            * ``Hierarchical`` scitype = hierarchical collection, for
              hierarchical forecasting. ``pd.DataFrame`` with 3 or more level row
              ``MultiIndex`` ``(hierarchy_1, ..., hierarchy_n, time)``

            For further details on data format, see glossary on :term:`mtype`.
            For usage, see forecasting tutorial ``examples/01_forecasting.ipynb``

        cv : temporal cross-validation generator inheriting from BaseSplitter, optional
            for example, ``SlidingWindowSplitter`` or ``ExpandingWindowSplitter``;
            default = ExpandingWindowSplitter with ``initial_window=1`` and defaults
            = individual data points in y/X are added and forecast one-by-one,
            ``initial_window = 1``, ``step_length = 1`` and ``fh = 1``

        X : time series in sktime compatible format, optional (default=None)
            Exogeneous time series for updating and forecasting
            Should be of same scitype (``Series``, ``Panel``, or ``Hierarchical``)
            as ``y`` in ``fit``.
            If ``self.get_tag("X-y-must-have-same-index")``,
            ``X.index`` must contain ``fh`` index reference.

        update_params : bool, optional (default=True)
            whether model parameters should be updated.
            If ``False``, only the cutoff is updated, model parameters
            (e.g., coefficients) are not updated.

        reset_forecaster : bool, optional (default=True)

            * if True, will not change the state of the forecaster,
              i.e., update/predict sequence is run with a copy,
              and cutoff, model parameters, data memory of self do not change

            * if False, will update self when the update/predict sequence is run
              as if update/predict were called directly

        Returns
        -------
        y_pred : object that tabulates point forecasts from multiple split batches
            format depends on pairs (cutoff, absolute horizon) forecast overall

            * if collection of absolute horizon points is unique:
              type is time series in sktime compatible data container format
              cutoff is suppressed in output
              has same type as the y that has been passed most recently:
              Series, Panel, Hierarchical scitype, same format (see above)

            * if collection of absolute horizon points is not unique:
              type is a pandas DataFrame, with row and col index being time stamps
              row index corresponds to cutoffs that are predicted from
              column index corresponds to absolute horizons that are predicted
              entry is the point prediction of col index predicted from row index
              entry is nan if no prediction is made at that (cutoff, horizon) pair
        """
        from sktime.split import ExpandingWindowSplitter

        if cv is None:
            cv = ExpandingWindowSplitter(initial_window=1)

        self.check_is_fitted()

        # input checks and minor coercions on X, y
        X_inner, y_inner, _, _ = self._check_X_y(X=X, y=y)

        cv = check_cv(cv)

        return self._predict_moving_cutoff(
            y=y_inner,
            cv=cv,
            X=X_inner,
            update_params=update_params,
            reset_forecaster=reset_forecaster,
        )

    def update_predict_single(
        self,
        y=None,
        fh=None,
        X=None,
        update_params=True,
    ):
        """Update model with new data and make forecasts.

        This method is useful for updating and making forecasts in a single step.

        If no estimator-specific update method has been implemented,
        default fall-back is first update, then predict.

        State required:
            Requires state to be "fitted".

        Accesses in self:
            Fitted model attributes ending in "_".
            self.cutoff, self._is_fitted
            If update_params=True, model attributes ending in "_".

        Writes to self:
            Updates self.cutoff and self._cutoff to last index seen in ``y``.
            If update_params=True,
                updates fitted model attributes ending in "_".

        Parameters
        ----------
        y : time series in ``sktime`` compatible data container format.
            Time series with which to update the forecaster.

            Individual data formats in ``sktime`` are so-called :term:`mtype`
            specifications, each mtype implements an abstract :term:`scitype`.

            * ``Series`` scitype = individual time series, vanilla forecasting.
              ``pd.DataFrame``, ``pd.Series``, or ``np.ndarray`` (1D or 2D)

            * ``Panel`` scitype = collection of time series, global/panel forecasting.
              ``pd.DataFrame`` with 2-level row ``MultiIndex`` ``(instance, time)``,
              ``3D np.ndarray`` ``(instance, variable, time)``,
              ``list`` of ``Series`` typed ``pd.DataFrame``

            * ``Hierarchical`` scitype = hierarchical collection, for
              hierarchical forecasting. ``pd.DataFrame`` with 3 or more level row
              ``MultiIndex`` ``(hierarchy_1, ..., hierarchy_n, time)``

            For further details on data format, see glossary on :term:`mtype`.
            For usage, see forecasting tutorial ``examples/01_forecasting.ipynb``

        fh : int, list, pd.Index coercible, or ``ForecastingHorizon``, default=None
            The forecasting horizon encoding the time stamps to forecast at.
            Should not be passed if has already been passed in ``fit``.
            If ``fh`` has not been passed in ``fit``, must be passed, not optional.

            * if ``fh`` is positive ``int``, it is interpreted as "forecast all periods
              between 1 and ``fh`` periods ahead", i.e., the end of a contiguous
              relative horizon from 1 to ``fh``.
            * if ``fh`` is array-like of ``int`` or, it is interpreted as
              "forecast all periods specified in the array",
              i.e., a relative horizon from the values in the array.
            * if ``fh`` is a non-positive integer, it is interpreted as
              "forecast the in-sample period", i.e., the relative horizon ``fh``.
            * if ``fh`` is of type ``pd.Index``, it is interpreted as an absolute
              horizon, as "forecast exactly the time points specified in the ``fh``".

            If ``fh`` is not None and not of type ``ForecastingHorizon``,
            it is coerced to ``ForecastingHorizon`` internally (via ``_check_fh``).
            Relative horizons result in ``ForecastingHorizon(fh, is_relative=True)``,
            and absolute horizons in ``ForecastingHorizon(fh, is_relative=False)``.

        X : time series in sktime compatible format, optional (default=None)
            Exogeneous time series for updating and forecasting
            Should be of same scitype (``Series``, ``Panel``, or ``Hierarchical``)
            as ``y`` in ``fit``.
            If ``self.get_tag("X-y-must-have-same-index")``,
            ``X.index`` must contain ``fh`` index reference.

        update_params : bool, optional (default=True)
            whether model parameters should be updated.
            If ``False``, only the cutoff is updated, model parameters
            (e.g., coefficients) are not updated.

        Returns
        -------
        y_pred : time series in sktime compatible data container format
            Point forecasts at ``fh``, with same index as ``fh``.
            ``y_pred`` has same type as the ``y`` that has been passed most recently:
            ``Series``, ``Panel``, ``Hierarchical`` scitype, same format (see above)
        """
        if y is None or (hasattr(y, "__len__") and len(y) == 0):
            warn(
                f"empty y passed to update_predict of {self}, "
                "no update was carried out",
                obj=self,
            )
            return self.predict(fh=fh, X=X)

        self.check_is_fitted()

        # input checks and minor coercions on X, y
        X_inner, y_inner, X_schema, y_schema = self._check_X_y(X=X, y=y)

        # update cutoff from y (subclasses may also pool data here, e.g. streams)
        # if remember_data is True, update internal X/y also
        self._update_y_X(y_inner, X_inner)

        # check fh and coerce to ForecastingHorizon, if not already passed in fit
        fh = self._check_fh(fh)
        matched_instances = self._resolve_fh_instances(fh)
        inner_fh = self._strip_fh_instances(fh)

        # checks and conversions complete, pass to inner update_predict_single
        if not self._is_vectorized:
            X_checked = self._validate_global_X_for_instances(
                X_inner, matched_instances
            )
            saved_fh = self._fh
            try:
                y_pred = self._update_predict_single(
                    y=y_inner, X=X_checked, fh=inner_fh, update_params=update_params
                )
            finally:
                self._fh = saved_fh
        else:
            X_checked = (
                self._validate_global_X_for_instances(X_inner, matched_instances)
                if matched_instances is not None
                and self._y_schema.iter_indices[0] is None
                else X_inner
            )
            y_pred = self._vectorize(
                "update_predict_single",
                y=(y_inner, y_schema),
                X=(X_checked, X_schema),
                fh=inner_fh,
                update_params=update_params,
            )

        y_pred = self._filter_output_by_instances(y_pred, matched_instances)

        # convert to output mtype, identical with last y mtype seen
        y_pred = convert_to(
            y_pred,
            self._y_metadata["mtype"],
            store=self._converter_store_y,
            store_behaviour="freeze",
        )

        return y_pred

    def predict_residuals(self, y=None, X=None):
        """Return residuals of time series forecasts.

        Residuals will be computed for forecasts at y.index.

        If fh must be passed in fit, must agree with y.index.
        If y is an np.ndarray, and no fh has been passed in fit,
        the residuals will be computed at a fh of range(len(y.shape[0]))

        State required:
            Requires state to be "fitted".
            If fh has been set, must correspond to index of y (pandas or integer)

        Accesses in self:
            Fitted model attributes ending in "_".
            self.cutoff, self._is_fitted

        Writes to self:
            Nothing.

        Parameters
        ----------
        y : time series in sktime compatible data container format
            Time series with ground truth observations, to compute residuals to.
            Must have same type, dimension, and indices as expected return of predict.

            Required; ground truth observations to compute residuals against.

        X : time series in sktime compatible format, optional (default=None)
            Exogeneous time series for updating and forecasting
            Should be of same scitype (``Series``, ``Panel``, or ``Hierarchical``)
            as ``y`` in ``fit``.
            If ``self.get_tag("X-y-must-have-same-index")``,
            ``X.index`` must contain both ``fh`` index reference and ``y.index``.

        Returns
        -------
        y_res : time series in ``sktime`` compatible data container format
            Forecast residuals at ``fh`, with same index as ``fh``.
            ``y_res`` has same type as the ``y`` that has been passed most recently:
            ``Series``, ``Panel``, ``Hierarchical`` scitype, same format (see above)
        """
        self.check_is_fitted()

        # clone self._fh to avoid any side-effects to self due to calling _check_fh
        # and predict()
        if self._fh is not None:
            fh_orig = deepcopy(self._fh)
        else:
            fh_orig = None

        # if no y is passed, the so far observed y is used
        if y is None and self.get_config()["remember_data"]:
            y = self._y
        elif y is None:
            raise ValueError(
                "Error in predict_residuals, this instance of "
                f"{self.__class__.__name__} does not retain training data."
                "To compute in-sample residuals on training data, "
                "pass the training data as the `y` argument to `predict_residuals` "
                "explicitly, or set the config remember_data to True,"
                " via `my_forecaster.set_config(remember_data=True)`."
            )

        # we want residuals, so fh must be the index of y
        # if data frame: take directly from y
        # to avoid issues with _set_fh, we convert to relative if self.fh is
        if isinstance(y, (pd.DataFrame, pd.Series)):
            fh = ForecastingHorizon(y.index, is_relative=False, freq=self._cutoff)
            if self._fh is not None and self.fh.is_relative:
                fh = fh.to_relative(self._cutoff)
            fh = self._check_fh(fh)
        # if np.ndarray, rows are not indexed
        # so will be interpreted as range(len), or existing fh if it is stored
        elif isinstance(y, np.ndarray):
            if self._fh is None:
                fh = range(y.shape[0])
            else:
                fh = self.fh
        else:
            raise TypeError("y must be a supported Series mtype")

        y_pred = self.predict(fh=fh, X=X)

        if type(y_pred) is not type(y):
            y = convert_to(y, self._y_metadata["mtype"])

        y_res = y - y_pred

        # write fh back to self that was given before calling predict_residuals to
        # avoid side-effects
        self._fh = fh_orig

        return y_res

    def score(self, y, X=None, fh=None):
        """Scores forecast against ground truth, using MAPE (non-symmetric).

        Parameters
        ----------
        y : pd.Series, pd.DataFrame, or np.ndarray (1D or 2D)
            Time series to score

        fh : int, list, pd.Index coercible, or ``ForecastingHorizon``, default=None
            The forecasting horizon encoding the time stamps to forecast at.
            Should not be passed if has already been passed in ``fit``.
            If ``fh`` has not been passed in ``fit``, must be passed, not optional.

            * if ``fh`` is positive ``int``, it is interpreted as "forecast all periods
              between 1 and ``fh`` periods ahead", i.e., the end of a contiguous
              relative horizon from 1 to ``fh``.
            * if ``fh`` is array-like of ``int`` or, it is interpreted as
              "forecast all periods specified in the array",
              i.e., a relative horizon from the values in the array.
            * if ``fh`` is a non-positive integer, it is interpreted as
              "forecast the in-sample period", i.e., the relative horizon ``fh``.
            * if ``fh`` is of type ``pd.Index``, it is interpreted as an absolute
              horizon, as "forecast exactly the time points specified in the ``fh``".

            If ``fh`` is not None and not of type ``ForecastingHorizon``,
            it is coerced to ``ForecastingHorizon`` internally (via ``_check_fh``).
            Relative horizons result in ``ForecastingHorizon(fh, is_relative=True)``,
            and absolute horizons in ``ForecastingHorizon(fh, is_relative=False)``.

        X : pd.DataFrame, or 2D np.array, optional (default=None)
            Exogeneous time series to score
            if self.get_tag("X-y-must-have-same-index"), X.index must contain y.index

        Returns
        -------
        score : float
            MAPE loss of self.predict(fh, X) with respect to y_test.

        See Also
        --------
        :meth:`sktime.performance_metrics.forecasting.mean_absolute_percentage_error`
        """
        # no input checks needed here, they will be performed
        # in predict and loss function
        from sktime.performance_metrics.forecasting import (
            mean_absolute_percentage_error,
        )

        y_pred = self.predict(fh, X)
        effective_fh = self._fh if fh is None else fh
        if (
            isinstance(effective_fh, ForecastingHorizon)
            and effective_fh.instances is not None
        ):
            matched_instances = self._resolve_fh_instances(effective_fh)
            if isinstance(getattr(y, "index", None), pd.MultiIndex):
                y = _filter_df_by_instances(y, matched_instances, context="y")

        # specify non-symmetric explicitly as it changed in the past
        return mean_absolute_percentage_error(y, y_pred, symmetric=False)

    def get_fitted_params(self, deep=True):
        """Get fitted parameters.

        State required:
            Requires state to be "fitted".

        Parameters
        ----------
        deep : bool, default=True
            Whether to return fitted parameters of components.

            * If True, will return a dict of parameter name : value for this object,
              including fitted parameters of fittable components
              (= BaseEstimator-valued parameters).
            * If False, will return a dict of parameter name : value for this object,
              but not include fitted parameters of components.

        Returns
        -------
        fitted_params : dict with str-valued keys
            Dictionary of fitted parameters, paramname : paramvalue
            keys-value pairs include:

            * always: all fitted parameters of this object, as via ``get_param_names``
              values are fitted parameter value for that key, of this object
            * if ``deep=True``, also contains keys/value pairs of component parameters
              parameters of components are indexed as ``[componentname]__[paramname]``
              all parameters of ``componentname`` appear as ``paramname`` with its value
            * if ``deep=True``, also contains arbitrary levels of component recursion,
              e.g., ``[componentname]__[componentcomponentname]__[paramname]``, etc

        Notes
        -----
        Pretrained parameters (set via ``pretrain``) are excluded from the result.
        Use ``get_pretrained_params`` to retrieve those.
        """
        # if self is not vectorized, run the default get_fitted_params
        if not getattr(self, "_is_vectorized", False):
            fitted_params = super().get_fitted_params(deep=deep)
        else:
            # otherwise, we delegate to the instances' get_fitted_params
            # instances' parameters are returned at dataframe-slice-like keys
            fitted_params = {}

            # forecasters contains a pd.DataFrame with the individual forecasters
            forecasters = self.forecasters_

            # return forecasters in the "forecasters" param
            fitted_params["forecasters"] = forecasters

            def _to_str(x):
                if isinstance(x, str):
                    x = f"'{x}'"
                return str(x)

            # populate fitted_params with forecasters and their parameters
            for ix, col in product(forecasters.index, forecasters.columns):
                fcst = forecasters.loc[ix, col]
                fcst_key = f"forecasters.loc[{_to_str(ix)},{_to_str(col)}]"
                fitted_params[fcst_key] = fcst
                fcst_params = fcst.get_fitted_params(deep=deep)
                for key, val in fcst_params.items():
                    fitted_params[f"{fcst_key}__{key}"] = val

        # Remove pretrained attributes from fitted params
        if hasattr(self, "_pretrained_attrs"):
            for attr in self._pretrained_attrs:
                fitted_params.pop(attr, None)

        return fitted_params

    def _check_X_y(self, X=None, y=None, y_inner_mtype=None, multivariate=None):
        """Check and coerce X/y for fit/predict/update functions.

        Parameters
        ----------
        y : pd.Series, pd.DataFrame, or np.ndarray (1D or 2D), optional (default=None)
            Time series to check.
        X : pd.DataFrame, or 2D np.array, optional (default=None)
            Exogeneous time series.
        y_inner_mtype : str, list of str, or None, optional (default=None)
            inner mtype(s) to convert y to; if None, uses ``y_inner_mtype`` tag
        multivariate : None, True or False, optional (default=None)
            if not-None, overrides the capability tag ``capability:multivariate``
            in internal behaviour. Overridden currently from: the ``pretrain`` method.

        Returns
        -------
        X_inner : Series, Panel, or Hierarchical object
                compatible with self.get_tag("X_inner_mtype") format
            Case 1: self.get_tag("X_inner_mtype") supports scitype of X, then
                converted/coerced version of X, mtype determined by "X_inner_mtype" tag
            Case 2: self.get_tag("X_inner_mtype") does not support scitype of X, then
                pandas multiindex version of X. The VectorizedDF is ``X_schema``.
            Case 3: None if X was None
        y_inner : Series, Panel, or Hierarchical object
                compatible with self.get_tag("y_inner_mtype") format
            Case 1: self.get_tag("y_inner_mtype") supports scitype of y, then
                converted/coerced version of y, mtype determined by "y_inner_mtype" tag
            Case 2: self.get_tag("y_inner_mtype") does not support scitype of y, then
                pandas multiindex version of y, iterated as the most complex
                supported scitype
                    (complexity order: Hierarchical > Panel > Series)
                The VectorizedDF is ``y_schema``.
            Case 3: None if y was None
        X_schema : VectorizedDF or None
            VectorizedDF of X in Case 2. None in Case 1 and Case 3.
        y_schema : VectorizedDF or None
            VectorizedDF of y in Case 2. None in Case 1 and Case 3.

        Raises
        ------
        TypeError if y or X is not one of the permissible Series mtypes
        TypeError if self.get_tag("X-y-must-have-same-index") is True
            and the index set of X is not a super-set of the index set of y

        Writes to self
        --------------
        _y_metadata : dict with str keys, metadata from checking y
        _converter_store_y : dict, metadata from conversion for back-conversion
        """
        if X is None and y is None:
            return None, None, None, None

        def _most_complex_scitype(scitypes, smaller_equal_than=None):
            """Return most complex scitype in a list of str."""
            if "Hierarchical" in scitypes and smaller_equal_than == "Hierarchical":
                return "Hierarchical"
            elif "Panel" in scitypes and smaller_equal_than != "Series":
                return "Panel"
            elif "Series" in scitypes:
                return "Series"
            else:
                raise ValueError(
                    f"Error in {type(self).__name__}, no series scitypes supported, "
                    "likely a bug in estimator: scitypes arg passed to "
                    f"_most_complex_scitype are {scitypes}"
                )

        def _check_missing(metadata, obj_name):
            """Check input metadata against self's missing capability tag."""
            if not self.get_tag("capability:missing_values"):
                msg = (
                    f"{type(self).__name__} cannot handle missing data (nans), "
                    f"but {obj_name} passed contained missing data."
                )
                if self.get_class_tag("capability:missing_values"):
                    msg = msg + (
                        f" Whether instances of {type(self).__name__} can handle "
                        "missing data depends on parameters of the instance, "
                        "e.g., estimator components."
                    )
                if metadata["has_nans"]:
                    raise ValueError(msg)

        # retrieve supported mtypes
        if y_inner_mtype is None:
            y_inner_mtype = _coerce_to_list(self.get_tag("y_inner_mtype"))
        else:
            y_inner_mtype = _coerce_to_list(y_inner_mtype)
        if multivariate is None:
            multivariate = self.get_tag("capability:multivariate")
        X_inner_mtype = _coerce_to_list(self.get_tag("X_inner_mtype"))
        y_inner_scitype = mtype_to_scitype(y_inner_mtype, return_unique=True)
        X_inner_scitype = mtype_to_scitype(X_inner_mtype, return_unique=True)

        ALLOWED_SCITYPES = ["Series", "Panel", "Hierarchical"]
        FORBIDDEN_MTYPES = ["numpyflat", "pd-wide"]

        mtypes_messages = []
        for scitype in ALLOWED_SCITYPES:
            mtypes = set(scitype_to_mtype(scitype))
            mtypes = list(mtypes.difference(FORBIDDEN_MTYPES))
            mtypes_messages.append(f'"For {scitype} scitype: {mtypes}. ')

        # checking y
        if y is not None:
            # request only required metadata from checks
            y_metadata_required = ["n_features", "feature_names", "feature_kind"]

            if not multivariate:
                y_metadata_required += ["is_univariate"]
            if not self.get_tag("capability:missing_values"):
                y_metadata_required += ["has_nans"]

            y_valid, y_msg, y_metadata = check_is_scitype(
                y,
                scitype=ALLOWED_SCITYPES,
                return_metadata=y_metadata_required,
                var_name="y",
            )

            msg_start = (
                f"Unsupported input data type in {self.__class__.__name__}, input y"
            )
            allowed_msg = (
                "Allowed scitypes for y in forecasting are "
                f"{', '.join(ALLOWED_SCITYPES)}, "
                "for instance a pandas.DataFrame with sktime compatible time indices, "
                "or with MultiIndex and last(-1) level an sktime compatible time index."
                " See the forecasting tutorial examples/01_forecasting.ipynb, or"
                " the data format tutorial examples/AA_datatypes_and_datasets.ipynb"
            )
            if not y_valid:
                check_is_error_msg(
                    y_msg,
                    var_name=msg_start,
                    allowed_msg=allowed_msg,
                    raise_exception=True,
                )

            if DtypeKind.CATEGORICAL in y_metadata["feature_kind"]:
                raise TypeError(
                    "Forecasters do not support categorical features in endogeneous y."
                )

            y_scitype = y_metadata["scitype"]
            self._y_metadata = y_metadata
            self._y_mtype_last_seen = y_metadata["mtype"]

            req_vec_because_rows = y_scitype not in y_inner_scitype
            req_vec_because_cols = not multivariate and not y_metadata["is_univariate"]
            requires_vectorization = req_vec_because_rows or req_vec_because_cols

            _check_missing(y_metadata, "y")

        else:
            # y_scitype is used below - set to None if y is None
            y_scitype = None
            requires_vectorization = False
        # end checking y

        # checking X
        if X is not None:
            # request only required metadata from checks
            X_metadata_required = ["feature_kind"]
            if not self.get_tag("capability:missing_values"):
                X_metadata_required += ["has_nans"]

            X_valid, X_msg, X_metadata = check_is_scitype(
                X,
                scitype=ALLOWED_SCITYPES,
                return_metadata=X_metadata_required,
                var_name="X",
            )

            msg_start = (
                f"Unsupported input data type in {self.__class__.__name__}, input X"
            )
            allowed_msg = (
                "Allowed scitypes for X in forecasting are None, "
                f"{', '.join(ALLOWED_SCITYPES)}, "
                "for instance a pandas.DataFrame with sktime compatible time indices, "
                "or with MultiIndex and last(-1) level an sktime compatible time index."
                " See the forecasting tutorial examples/01_forecasting.ipynb, or"
                " the data format tutorial examples/AA_datatypes_and_datasets.ipynb"
            )
            if not X_valid:
                check_is_error_msg(
                    X_msg,
                    var_name=msg_start,
                    allowed_msg=allowed_msg,
                    raise_exception=True,
                )

            if (
                self.get_tag("capability:exogenous")
                and DtypeKind.CATEGORICAL in X_metadata["feature_kind"]
                and not self.get_tag("capability:categorical_in_X")
            ):
                # replace error with encoding logic in next step.
                raise TypeError(
                    f"Forecaster {self} does not support categorical features in "
                    "exogenous X."
                )

            X_scitype = X_metadata["scitype"]
            X_requires_vectorization = X_scitype not in X_inner_scitype
            requires_vectorization = requires_vectorization or X_requires_vectorization

            _check_missing(X_metadata, "X")

        else:
            # X_scitype is used below - set to None if X is None
            X_scitype = None

        # extra check: if X is ignored by inner methods, pass None to them
        if not self.get_tag("capability:exogenous"):
            X = None
            X_scitype = None
        # end checking X

        # compatibility checks between X and y
        if X is not None and y is not None:
            if self.get_tag("X-y-must-have-same-index"):
                # currently, check_equal_time_index only works for Series
                # TODO: fix this so the check is general, using get_time_index
                if self.get_tag("capability:exogenous") and X_scitype == "Series":
                    check_equal_time_index(X, y, mode="contains")

            if y_scitype != X_scitype:
                raise TypeError("X and y must have the same scitype")
        # end compatibility checking X and y

        # TODO: add tests that :
        #   y_inner_scitype are same as X_inner_scitype
        #   y_inner_scitype always includes "less index" scitypes

        # convert X & y to supported inner type, if necessary
        #####################################################

        # convert X and y to a supported internal mtype
        #  it X/y mtype is already supported, no conversion takes place
        #  if X/y is None, then no conversion takes place (returns None)
        #  if vectorization is required, we wrap in Vect

        if not requires_vectorization:
            # converts y, skips conversion if already of right type
            y_inner = convert_to(
                y,
                to_type=y_inner_mtype,
                as_scitype=y_scitype,  # we are dealing with series
                store=self._converter_store_y,
                store_behaviour="reset",
            )

            # converts X, converts None to None if X is None
            X_inner = convert_to(
                X,
                to_type=X_inner_mtype,
                as_scitype=X_scitype,  # we are dealing with series
            )
            X_schema = y_schema = None
        else:
            iterate_as = _most_complex_scitype(
                y_inner_scitype, smaller_equal_than=y_scitype
            )
            # vectorized: both frames are pandas multiindex; schemas are separate
            if y is not None:
                y_schema, y_inner = prepare_VectorizedDF(
                    X=y,
                    iterate_as=iterate_as,
                    is_scitype=y_scitype,
                    iterate_cols=req_vec_because_cols,
                    # store=self._converter_store_y,
                    # store_behaviour="reset",
                )
            else:
                y_inner = None
                y_schema = None

            # X is row-vectorized only; column repeats are driven by y_schema
            if X is not None:
                X_schema, X_inner = prepare_VectorizedDF(
                    X=X, iterate_as=iterate_as, is_scitype=X_scitype
                )
            else:
                X_inner = None
                X_schema = None

        return X_inner, y_inner, X_schema, y_schema

    def _check_X(self, X=None):
        """Shorthand for _check_X_y with one argument X, see _check_X_y.

        Returns
        -------
        X_inner : converted X, or pandas multiindex when vectorized
        X_schema : VectorizedDF or None
        """
        X_inner, _, X_schema, _ = self._check_X_y(X=X)
        return X_inner, X_schema

    def _update_X(self, X, enforce_index_type=None):
        if X is not None and self.get_config()["remember_data"]:
            X = check_X(X, enforce_index_type=enforce_index_type)
            self._X = update_data(self._X, X)

    def _update_y_X(self, y, X=None, enforce_index_type=None):
        """Update cutoff from newly seen training data.

        Writes to self:
        cutoff : is set to latest index seen in y

        Parameters
        ----------
        y : pd.Series, pd.DataFrame, or np.ndarray (1D or 2D)
            Endogenous time series
        X : pd.DataFrame or 2D np.ndarray, optional (default=None)
            Exogeneous time series
        enforce_index_type : type, optional (default=None)
            Ignored by the base implementation; kept for subclass overrides.
        """
        if y is not None:
            self._set_cutoff_from_y(y)

        # if remember_data config is set, update stored _y
        if y is not None and self.get_config()["remember_data"]:
            # if _y does not exist yet, initialize it with y
            if not hasattr(self, "_y") or self._y is None or not self.is_fitted:
                self._y = y
            else:
                self._y = update_data(self._y, y)

            # set cutoff to the end of the observation horizon
            self._set_cutoff_from_y(y)

        if X is not None and self.get_config()["remember_data"]:
            # if _X does not exist yet, initialize it with X
            if not hasattr(self, "_X") or self._X is None or not self.is_fitted:
                self._X = X
            else:
                self._X = update_data(self._X, X)

    @property
    def cutoff(self):
        """Cut-off = "present time" state of forecaster.

        Returns
        -------
        cutoff : pandas compatible index element, or None
            pandas compatible index element, if cutoff has been set; None otherwise
        """
        if not hasattr(self, "_cutoff"):
            return None
        else:
            return self._cutoff

    def _set_cutoff(self, cutoff):
        """Set and update cutoff.

        Parameters
        ----------
        cutoff: pandas compatible index or index element

        Notes
        -----
        Set self._cutoff to ``cutoff``, coerced to a pandas.Index.
        """
        if not isinstance(cutoff, pd.Index):
            cutoff = pd.Index([cutoff])
        self._cutoff = cutoff

    def _set_cutoff_from_y(self, y):
        """Set and update cutoff from series y.

        Parameters
        ----------
        y : sktime compatible time series data container
            must be of one of the following mtypes:
                pd.Series, pd.DataFrame, np.ndarray, of Series scitype
                pd.multiindex, numpy3D, nested_univ, df-list, of Panel scitype
                pd_multiindex_hier, of Hierarchical scitype

        Notes
        -----
        Set self._cutoff to pandas.Index containing latest index seen in ``y``.
        """
        cutoff_idx = get_cutoff(y, self.cutoff, return_index=True)
        self._cutoff = cutoff_idx

    @property
    def fh(self):
        """Forecasting horizon that was passed."""
        # raise error if some method tries to accessed it before it has been set
        if self._fh is None:
            raise ValueError(
                f"No `fh` has been set yet, in this instance of "
                f"{self.__class__.__name__}, "
                "please specify `fh` in `fit` or `predict`"
            )

        return self._fh

    def _check_fh(self, fh, pred_int=False):
        """Check, set and update the forecasting horizon.

        Called from all methods where fh can be passed:
            fit, predict-like, update-like

        Reads and writes to self._fh.
        Reads self._cutoff, self._is_fitted, self._is_vectorized.

        Therefore, requires self._check_X_y(X=X, y=y) and
        self._update_y_X(y_inner, X_inner) to have been run at least once.

        Writes fh to self._fh if does not exist.
        Checks equality of fh with self._fh if exists, raises error if not equal.
        Assigns the frequency inferred from the cutoff
        to the returned forecasting horizon object.

        Parameters
        ----------
        fh : int, list, pd.Index coercible, or ``ForecastingHorizon``, default=None
            If fh is not None and not of type ForecastingHorizon it is coerced to
            ForecastingHorizon (e.g. in sktime.utils.validation.forecasting.check_fh)
            In particular, if fh is of type pd.Index it is coerced via
            ForecastingHorizon(fh, is_relative=False)
        pred_int: Check pred_int:insample tag instead of insample tag.

        Returns
        -------
        self._fh : ForecastingHorizon or None
            if ForecastingHorizon, last passed fh coerced to ForecastingHorizon

        Raises
        ------
        ValueError if self._fh exists and is inconsistent with fh
        ValueError if fh is not passed (None) in a case where it must be:
            - in fit, if self has the tag "requires-fh-in-fit" (value True)
            - in predict, if it has not been passed in fit
        """
        requires_fh = self.get_tag("requires-fh-in-fit")

        msg = (
            f"This is because fitting of the "
            f"forecaster {self.__class__.__name__} "
            f"depends on `fh`. "
        )

        # below loop treats four cases from three conditions:
        #  A. forecaster is fitted yes/no - self.is_fitted
        #  B. no fh is passed yes/no - fh is None
        #  C. fh is optional in fit yes/no - optfh

        # B. no fh is passed
        if fh is None:
            # A. strategy fitted (call of predict or similar)
            if self.is_fitted:
                # in case C. fh is optional in fit:
                # if there is none from before, there is none overall - raise error
                if not requires_fh and self._fh is None:
                    raise ValueError(
                        "The forecasting horizon `fh` must be passed "
                        "either to `fit` or `predict`, but was found in neither "
                        f"call of this {self.__class__.__name__} instance's methods."
                    )
                # in case C. fh is not optional in fit: this is fine
                # any error would have already been caught in fit

            # A. strategy not fitted (call of fit)
            elif requires_fh:
                # in case fh is not optional in fit:
                # fh must be passed in fit
                raise ValueError(
                    "The forecasting horizon `fh` must be passed to "
                    f"`fit` of {self.__class__.__name__}, but none was found. " + msg
                )
                # in case C. fh is optional in fit:
                # this is fine, nothing to check/raise
            effective_fh = self._fh

        # B. fh is passed
        else:
            # If fh is passed, coerce to ForecastingHorizon and validate (all cases)

            # if vectorized only check freq against the inner loop cutoff (check each
            # fcstr) since cutoff/frequency can be different for each compared to the
            # entire panel but the same relative fh
            if getattr(self, "_is_vectorized", False):
                fh = check_fh(fh=fh)
            else:
                fh = check_fh(fh=fh, freq=self._cutoff)

            # fh is written to self if one of the following is true
            # - estimator has not been fitted yet (for safety from side effects)
            # - fh has not been seen yet
            # - fh has been seen, but was optional in fit,
            #     this means fh needs not be same and can be overwritten
            if not requires_fh or not self._fh or not self.is_fitted:
                self._fh = fh
                effective_fh = fh
            # there is one error condition:
            # - fh is mandatory in fit, i.e., fh in predict must be same if passed
            # - fh already passed, and estimator is fitted
            # - fh that was passed in fit is not the same as seen in predict
            # note that elif means: optfh == False, and self.is_fitted == True
            elif self._fh and not np.array_equal(
                self._strip_fh_instances(fh), self._strip_fh_instances(self._fh)
            ):
                # raise error if existing fh and new one don't match
                raise ValueError(
                    "A different forecasting horizon `fh` has been "
                    "provided from "
                    "the one seen already in `fit`, in this instance of "
                    f"{self.__class__.__name__}. "
                    "If you want to change the forecasting "
                    "horizon, please re-fit the forecaster. " + msg
                )
            # if existing one and new match, preserve fitted time semantics
            elif _instances_equal(fh.instances, self._fh.instances):
                effective_fh = self._fh
            else:
                effective_fh = self._fh._new(instances=fh.instances)
        in_sample_pred = (
            self.get_tag("capability:insample")
            if not pred_int
            else self.get_tag("capability:pred_int:insample")
        )
        if (
            not in_sample_pred
            and effective_fh is not None
            and not effective_fh.is_all_out_of_sample(self._cutoff)
        ):
            msg = (
                f"{self.__class__.__name__} "
                f"can not perform in-sample prediction. "
                f"Found fh with in sample index: "
                f"{effective_fh}"
            )
            raise NotImplementedError(msg)

        return effective_fh

    def _vectorize(self, methodname, **kwargs):
        """Vectorized/iterated loop over method of BaseForecaster.

        Notes
        -----
        - Uses forecasters_ attribute to store one forecaster per loop index.
        - ``y`` and ``X`` are ``(frame, schema)`` when ``schema`` is a
          ``VectorizedDF``. Otherwise they are the data itself.
        - ``y`` stays in ``kwargs`` so ``vectorize_est`` explodes it once, as ``args``.
        - ``X`` is row-only, so it is moved to ``args_rowvec``.
        - Predict methods omit ``y`` and reconstruct with ``schema`` stored during
          vectorization of fit.
        """
        FIT_METHODS = ["fit", "update"]
        PREDICT_METHODS = [
            "predict",
            "update_predict_single",
            "predict_quantiles",
            "predict_interval",
            "predict_var",
        ]

        # X is row-vectorized; pop it so it is not also exploded as args.
        # y stays in kwargs and is exploded once, together with its schema.
        # A pair is sliced only when the second element is a VectorizedDF.
        X = kwargs.pop("X", None)
        y = kwargs.get("y", None)
        y_schema = y[1] if y else None
        matched_instances = kwargs.pop("matched_instances", None)

        kwargs["args_rowvec"] = {"X": X}
        kwargs["rowname_default"] = "forecasters"
        kwargs["colname_default"] = "forecasters"
        kwargs["varname_of_self"] = "y"

        backend = self.get_config()["backend:parallel"]
        backend_params = self.get_config()["backend:parallel:params"]

        # fit-like methods: store y schema, then run method; clone first if fit
        if methodname in FIT_METHODS:
            self._y_schema = y_schema
            if "fh" in kwargs:
                kwargs["fh"] = self._strip_fh_instances(kwargs["fh"])

            if methodname == "fit":
                forecasters_ = self._y_schema.vectorize_est(
                    self,
                    method="clone",
                    rowname_default="forecasters",
                    colname_default="forecasters",
                    backend=backend,
                    backend_params=backend_params,
                )
            else:
                forecasters_ = self.forecasters_

            self.forecasters_ = self._y_schema.vectorize_est(
                forecasters_,
                method=methodname,
                backend=backend,
                backend_params=backend_params,
                **kwargs,
            )
            return self

        # predict-like methods: return as list, then run through reconstruct
        # to obtain a pandas based container in one of the pandas mtype formats
        elif methodname in PREDICT_METHODS:
            if methodname == "update_predict_single":
                self._y_schema = y_schema
            (
                pred_schema,
                pred_forecasters,
                pred_X,
                inner_fh,
                needs_post_filter,
            ) = self._prepare_vectorized_predict_subset(
                X=X, fh=kwargs.get("fh"), matched_instances=matched_instances
            )
            kwargs["args_rowvec"] = {"X": pred_X}
            if "fh" in kwargs:
                kwargs["fh"] = inner_fh
            y_preds = pred_schema.vectorize_est(
                pred_forecasters,
                method=methodname,
                return_type="list",
                backend=backend,
                backend_params=backend_params,
                **kwargs,
            )

            # if we vectorize over columns,
            #   we need to replace top column level with variable names - part 1
            m = len(pred_forecasters.columns)
            col_multiindex = "multiindex" if m > 1 else "none"
            y_pred = pred_schema.reconstruct(
                y_preds, overwrite_index=True, col_multiindex=col_multiindex
            )
            # if vectorize over columns replace top column level with variable names
            if col_multiindex == "multiindex":
                y_pred.columns = y_pred.columns.droplevel(1)
            if needs_post_filter:
                y_pred = _filter_df_by_instances(y_pred, matched_instances)
            return y_pred

    def _fit(self, y, X, fh):
        """Fit forecaster to training data.

        private _fit containing the core logic, called from fit

        Writes to self:
            Sets fitted model attributes ending in "_".

        Parameters
        ----------
        y : sktime time series object
            guaranteed to be of a type in self.get_tag("y_inner_mtype")
            Time series to which to fit the forecaster.

            * if self.get_tag("capability:multivariate")==False:
              guaranteed to be univariate (e.g., single-column for DataFrame)
            * if self.get_tag("capability:multivariate")==True: no restrictions apply,
              the method should handle uni- and multivariate y appropriately

        fh : guaranteed to be ForecastingHorizon or None, optional (default=None)
            The forecasting horizon with the steps ahead to predict.
            Required (non-optional) here if self.get_tag("requires-fh-in-fit")==True
            Otherwise, if not passed in _fit, guaranteed to be passed in _predict
            None if not passed, ForecastingHorizon otherwise.

        X : optional (default=None)
            guaranteed to be of a type in self.get_tag("X_inner_mtype")
            Exogeneous time series to fit to.

        Returns
        -------
        self : reference to self
        """
        raise NotImplementedError("abstract method")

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
        fh : guaranteed to be ForecastingHorizon
            The forecasting horizon with the steps ahead to predict.
            Always guaranteed to be passed here.

        X : optional (default=None)
            guaranteed to be of a type in self.get_tag("X_inner_mtype")
            Exogeneous time series for the forecast

        Returns
        -------
        y_pred : pd.Series
            Point predictions
        """
        raise NotImplementedError("abstract method")

    def _pretrain(self, y, X=None, fh=None):
        """Pretrain forecaster on training data, first pretraining batch.

        Returns
        -------
        self : reference to self
        """
        # the default simply discards the data, i.e., no pretraining happens
        return self

    def _pretrain_update(self, y, X=None, fh=None):
        """Pretrain forecaster on training data, if already pretrained.

        Returns
        -------
        self : reference to self
        """
        # the default calls _pretrain
        return self._pretrain(y=y, X=X, fh=fh)

    def _update(self, y, X=None, update_params=True):
        """Update time series to incremental training data.

        private _update containing the core logic, called from update

        State required:
            Requires state to be "fitted".

        Accesses in self:
            Fitted model attributes ending in "_"
            self.cutoff

        Writes to self:
            Sets fitted model attributes ending in "_", if update_params=True.
            Does not write to self if update_params=False.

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
        # Leaf estimators that need a current snapshot should override `_update`
        # to append to their own `_cur_y` / `_cur_X`. To pool and refit, use
        # forecasting.stream compositors (e.g. UpdateRefitsEvery).
        if update_params and self.get_config()["remember_data"]:
            # default to re-fitting if update is not implemented
            warn(
                f"NotImplementedWarning: {self.__class__.__name__} "
                f"does not have a custom `update` method implemented. "
                f"{self.__class__.__name__} will be refit each time "
                f"`update` is called with update_params=True. "
                "To pool data and control refit frequency, wrap with "
                "``UpdateRefitsEvery`` from ``sktime.forecasting.stream`` "
                "(e.g. ``refit_interval=0`` to refit every update, or a "
                "larger interval / ``UpdateEvery`` to refit less often).",
                obj=self,
            )
            # we need to overwrite the mtype last seen and converter store,
            # since the _y may have been converted
            mtype_last_seen = self._y_mtype_last_seen
            y_metadata = self._y_metadata
            _converter_store_y = self._converter_store_y
            # refit with updated data, not only passed data
            self.fit(y=self._y, X=self._X, fh=self._fh)
            # todo: should probably be self._fit, not self.fit
            # but looping to self.fit for now to avoid interface break
            self._y_mtype_last_seen = mtype_last_seen
            self._y_metadata = y_metadata
            self._converter_store_y = _converter_store_y
        elif not self.get_config()["remember_data"]:
            # cutoff was already advanced by public ``update``; parameters
            # are intentionally left unchanged when there is no base data
            # pool and no leaf ``_update`` override
            warn(
                f"NotImplementedWarning: {type(self).__name__} "
                "does not have a custom `update` method implemented, "
                "and ``remember_data=False``, so `update` with "
                "update_params=True leaves model parameters unchanged - "
                "only the cutoff advances, same as update_params=False. "
                "To pool history and refit on update, wrap with "
                "``UpdateRefitsEvery`` from ``sktime.forecasting.stream`` "
                "with ``refit_interval=0`` to refit every update. "
                "To keep the legacy base data pool while it exists, set "
                "``remember_data=True`` via ``set_config``.",
                obj=self,
            )

        # if update_params=False, and there are no components, do nothing
        # if update_params=False, and there are components, we update cutoffs
        elif self.is_composite():
            # default to calling component _updates if update is not implemented
            warn(
                f"NotImplementedWarning: {self.__class__.__name__} "
                f"does not have a custom `update` method implemented. "
                f"{self.__class__.__name__} will update all component cutoffs each time"
                f" `update` is called with update_params=False.",
                obj=self,
            )
            comp_forecasters = self._components(base_class=BaseForecaster)
            for comp in comp_forecasters.values():
                comp.update(y=y, X=X, update_params=False)

        return self

    def _update_predict_single(
        self,
        y,
        fh,
        X=None,
        update_params=True,
    ):
        """Update forecaster and then make forecasts.

        Implements default behaviour of calling update and predict sequentially, but can
        be overwritten by subclasses to implement more efficient updating algorithms
        when available.
        """
        self.update(y=y, X=X, update_params=update_params)
        return self.predict(fh=fh, X=X)

    def _predict_moving_cutoff(
        self, y, cv, X=None, update_params=True, reset_forecaster=True
    ):
        """Make single-step or multi-step moving cutoff predictions.

        Parameters
        ----------
        y : time series in sktime compatible data container format
            Time series to which to fit the forecaster in the update.
            y can be in one of the following formats, must be same scitype as in fit:

            Series scitype: pd.Series, pd.DataFrame, or np.ndarray (1D or 2D)
                for vanilla forecasting, one time series
            Panel scitype: pd.DataFrame with 2-level row MultiIndex,
                3D np.ndarray, list of Series pd.DataFrame, or nested pd.DataFrame
                for global or panel forecasting
            Hierarchical scitype: pd.DataFrame with 3 or more level row MultiIndex
                for hierarchical forecasting

            For further details:
                on usage, see forecasting tutorial examples/01_forecasting.ipynb
                on specification of formats, examples/AA_datatypes_and_datasets.ipynb

        cv : temporal cross-validation generator, optional (default=None)
        X : time series in sktime compatible format, optional (default=None)
                Exogeneous time series for updating and forecasting
            Should be of same scitype (Series, Panel, or Hierarchical) as y
            if self.get_tag("X-y-must-have-same-index"),
                X.index must contain y.index and fh.index both
            there are no restrictions on number of columns (unlike for y)
        update_params : bool, optional (default=True)
            whether model parameters should be updated in each update step
        reset_forecaster : bool, optional (default=True)
            if True, will not change the state of the forecaster,
                i.e., update/predict sequence is run with a copy,
                and cutoff, model parameters, data memory of self do not change
            if False, will update self when the update/predict sequence is run
                as if update/predict were called directly

        Returns
        -------
        y_pred = pd.Series
        """
        fh = cv.get_fh()
        y_preds = []
        cutoffs = []

        # enter into a detached cutoff mode, if reset_forecaster is True
        if reset_forecaster:
            self_copy = deepcopy(self)
        # otherwise just work with a reference to self
        else:
            self_copy = self

        # set cutoff to time point before data
        y_first_index = get_cutoff(y, return_index=True, reverse_order=True)
        self_copy._set_cutoff(_shift(y_first_index, by=-1, return_index=True))

        # iterate over data
        for new_window, _ in cv.split(y):
            y_new = y.iloc[new_window]

            # we use `update_predict_single` here
            #  this updates the forecasting horizon
            y_pred = self_copy.update_predict_single(
                y=y_new,
                fh=fh,
                X=X,
                update_params=update_params,
            )
            y_preds.append(y_pred)
            cutoffs.append(self_copy.cutoff)

            for i in range(len(y_preds)):
                y_preds[i] = convert_to(
                    y_preds[i],
                    self._y_metadata["mtype"],
                    store=self._converter_store_y,
                    store_behaviour="freeze",
                )
        return _format_moving_cutoff_predictions(y_preds, cutoffs)

    def _get_varnames(self):
        """Return variable column for DataFrame-like returns.

        Primarily used as helper for probabilistic predict-like methods.
        Assumes that _check_X_y has been called, and self._y_metadata set.

        Returns
        -------
        varnames : iterable of integer or str variable names
            can be list or pd.Index
            variable names for DataFrame-like returns
            identical to self._y_varnames if this attribute exists
        """
        featnames = self._y_metadata["feature_names"]
        return featnames

    def _get_columns(self, method="predict", **kwargs):
        """Return column names for DataFrame-like returns.

        Primarily used as helper for probabilistic predict-like methods.
        Assumes that _check_X_y has been called, and self._y_metadata set.

        Parameter
        ---------
        method : str, optional (default="predict")
            method for which to return column names
            one of "predict", "predict_interval", "predict_quantiles", "predict_var"
        kwargs : dict
            additional keyword arguments passed to private method
            important: args to private method, e.g., _predict, _predict_interval

        Returns
        -------
        columns : pd.Index
            column names
        """
        featnames = self._get_varnames()

        if method in ["predict", "predict_var"]:
            return featnames
        else:
            assert method in ["predict_interval", "predict_quantiles"]

        if method == "predict_interval":
            coverage = kwargs.get("coverage", None)
            if coverage is None:
                raise ValueError(
                    "coverage must be passed to _get_columns for predict_interval"
                )
            return pd.MultiIndex.from_product([featnames, coverage, ["lower", "upper"]])

        if method == "predict_quantiles":
            alpha = kwargs.get("alpha", None)
            if alpha is None:
                raise ValueError(
                    "alpha must be passed to _get_columns for predict_quantiles"
                )
            return pd.MultiIndex.from_product([featnames, alpha])


# initialize dynamic docstrings
BaseForecaster._init_dynamic_doc()


def _format_moving_cutoff_predictions(y_preds, cutoffs):
    """Format moving-cutoff predictions.

    Parameters
    ----------
    y_preds: list of pd.Series or pd.DataFrames, of length n
            must have equal index and equal columns
    cutoffs: iterable of cutoffs, of length n

    Returns
    -------
    y_pred: pd.DataFrame, composed of entries of y_preds
        if length of elements in y_preds is 2 or larger:
            row-index = index common to the y_preds elements
            col-index = (cutoff[i], y_pred.column)
            entry is forecast at horizon given by row, from cutoff/variable at column
        if length of elements in y_preds is 1:
            row-index = forecasting horizon
            col-index = y_pred.column
    """
    # check that input format is correct
    if not isinstance(y_preds, list):
        raise ValueError(f"`y_preds` must be a list, but found: {type(y_preds)}")
    if len(y_preds) == 0:
        return pd.DataFrame(columns=cutoffs)
    if not isinstance(y_preds[0], (pd.DataFrame, pd.Series)):
        raise ValueError("y_preds must be a list of pd.Series or pd.DataFrame")
    ylen = len(y_preds[0])
    ytype = type(y_preds[0])
    if isinstance(y_preds[0], pd.DataFrame):
        ycols = y_preds[0].columns
    for i, y_pred in enumerate(y_preds):
        if not isinstance(y_pred, ytype):
            raise ValueError(
                "all elements of y_preds must be of the same type, "
                f"but y_pred[0] is {ytype} and y_pred[{i}] is {type(y_pred)}"
            )
        if not len(y_pred) == ylen:
            raise ValueError("all elements of y_preds must be of the same length")
    if isinstance(y_preds[0], pd.DataFrame):
        for y_pred in y_preds:
            if not y_pred.columns.equals(ycols):
                raise ValueError("all elements of y_preds must have the same columns")

    if len(y_preds[0]) == 1:
        # return series for single step ahead predictions
        y_pred = pd.concat(y_preds)
    else:
        cutoffs = [cutoff[0] for cutoff in cutoffs]
        y_pred = pd.concat(y_preds, axis=1, keys=cutoffs)

    if not y_pred.index.is_monotonic_increasing:
        y_pred = y_pred.sort_index()

    if hasattr(y_preds[0], "columns") and not isinstance(y_pred.columns, pd.MultiIndex):
        col_ordered = y_preds[0].columns
        y_pred = y_pred.loc[:, col_ordered]

    return y_pred
