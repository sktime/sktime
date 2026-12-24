# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Intermediate base class mixin with common functionality for panel tasks.

Inherits from _PretrainMixin and BaseEstimator, descendents are:

BaseClassifier
BaseRegressor
"""

__author__ = ["fkiraly"]
__all__ = ["BasePanelMixin"]

from numbers import Integral

import numpy as np
import pandas as pd
from skbase.utils.dependencies import _check_estimator_deps

from sktime.base import BaseEstimator
from sktime.base._pretrain import _PretrainMixin
from sktime.utils.warnings import warn


class BasePanelMixin(_PretrainMixin, BaseEstimator):
    """Abstract base class for time series panel tasks, e.g., classifiers, regressors.

    The class contains boilerplate for checks and data conversions,
    which are common to multiple descendants, most importantly,
    BaseClassifier and BaseRegressor.

    Also contains the ``pretrain`` logic shared by descendants, and the
    pretrain state logic inherited from ``_PretrainMixin``.
    Inheriting classes must set ``self._state = "new"`` in ``__init__``.
    """

    # convenience constant to control which metadata of input data
    # are regularly retrieved in input checks
    METADATA_REQ_IN_CHECKS = [
        "n_instances",
        "has_nans",
        "is_univariate",
        "is_equal_length",
    ]

    # attribute name where vectorized estimators are stored
    VECTORIZATION_ATTR = "estimators_"  # e.g., classifiers_, regressors_

    # used in error messages
    TASK = "panel data tasks"  # e.g., classification, regression
    EST_TYPE = "estimator"  # e.g., classifier, regressor
    EST_TYPE_PLURAL = "estimators"  # e.g., classifiers, regressors

    def pretrain(self, X, y=None):
        """Pretrain estimator on a collection of time series.

        Pretrains the estimator on Panel data, before it is fitted to the data of
        a specific task via ``fit``. ``fit`` after ``pretrain`` retains the
        pretrained state, and only adds the state specific to the task.

        Only estimators with the ``capability:pretrain`` tag set to ``True``
        learn from the data. For all other estimators, ``pretrain`` is a no-op:
        the data is checked, nothing is stored, and only the state changes.

        For estimators with the ``capability:pretrain`` tag, if ``pretrain`` is
        called when the estimator is already pretrained, the internal
        ``_pretrain_update`` method is called instead of ``_pretrain``.
        By default, this pretrains again on the new data only, replacing the
        previous pretrained state.

        If called when the estimator is in the ``"fitted"`` state, the fitted state
        is discarded first, while the pretrained state is retained, as in a refit.
        The estimator then needs to be fitted again before ``predict`` is called.

        State change:
            Changes state to ``"pretrained"``.

        Writes to self:

            * Sets ``self.state`` to ``"pretrained"``.
            * If the ``capability:pretrain`` tag is ``True``, sets pretrained
              model attributes ending in ``"_"``, inspectable via
              ``get_pretrained_params``.
            * If the estimator was fitted, removes fitted model attributes.

        Parameters
        ----------
        X : sktime compatible time series panel data container of Panel scitype
            time series to pretrain the estimator on.

            Can be in any :term:`mtype` of ``Panel`` :term:`scitype`, for instance:

            * pd-multiindex: pd.DataFrame with columns = variables,
              index = pd.MultiIndex with first level = instance indices,
              second level = time indices
            * numpy3D: 3D np.array (any number of dimensions, equal length series)
              of shape [n_instances, n_dimensions, series_length]
            * or of any other supported ``Panel`` :term:`mtype`

            for list of mtypes, see ``datatypes.SCITYPE_REGISTER``

            for specifications, see ``examples/AA_datatypes_and_datasets.ipynb``

            Not all estimators support panels with multivariate or unequal length
            series, see the :ref:`tag reference <panel_tags>` for details.

        y : sktime compatible tabular data container, Table scitype, optional
            (default=None)
            labels or target values of a pretraining task,
            0-th indices correspond to instance indices in X.
            supported sktime types: np.ndarray (1D, 2D), pd.Series, pd.DataFrame

            Need not be the labels or targets of the task passed to ``fit``,
            for instance, a classifier can be pretrained on different classes.
            If None, the estimator is pretrained on ``X`` only,
            e.g., self-supervised, if the estimator supports this.

        Returns
        -------
        self : reference to self

        Raises
        ------
        TypeError
            If ``y`` has more than one column, and the estimator does not
            support multioutput, as ``pretrain`` does not vectorize over
            columns of ``y``.

        See Also
        --------
        fit : Fit estimator to the data of a specific task.
        get_pretrained_params : Retrieve parameters set during pretraining.
        state : Current state of the estimator.
        """
        _check_estimator_deps(self)

        X_inner, y_inner = self._check_pretrain_input(X, y)

        # pretrain after fit: discard fitted state, retain pretrained state,
        # so no stale fitted attributes remain in the "pretrained" state
        if self._state == "fitted":
            self._reset_at("pretrained")

        # estimators without pretrain capability: no-op, only the state changes
        can_pretrain = self.get_tag(
            "capability:pretrain", tag_value_default=False, raise_error=False
        )
        if not can_pretrain:
            self._state = "pretrained"
            return self

        return self._pretrain_and_track(X=X_inner, y=y_inner)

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
        fitted_params = super().get_fitted_params(deep=deep)

        # Remove pretrained attributes from fitted params, and their components.
        # Keys of fitted params are attribute names without the trailing "_".
        pretrained = {attr[:-1] for attr in getattr(self, "_pretrained_attrs", [])}
        return {
            key: value
            for key, value in fitted_params.items()
            if key.partition("__")[0] not in pretrained
        }

    def _check_pretrain_input(self, X, y=None):
        """Check and convert X and y for pretrain.

        Applies the same checks and conversions as ``fit``, except that
        ``y`` is optional, and ``y`` with more than one column is not vectorized.
        Does not write task-specific state to ``self``.

        Parameters
        ----------
        X : any object, to check and convert
            should be of a supported Panel mtype or 2D numpy.ndarray
        y : any object, or None, optional (default=None)
            if not None, should be of a supported Table mtype

        Returns
        -------
        X_inner : X converted to the mtype in the ``X_inner_mtype`` tag
        y_inner : y converted to the mtype in the ``y_inner_mtype`` tag,
            or None if y was None

        Raises
        ------
        TypeError
            If ``y`` would require vectorization, i.e., has more than one column,
            and the estimator does not support multioutput.
        ValueError
            If ``X`` or ``y`` are of invalid type, or the estimator's capabilities
            do not handle the data.
        """
        # pretrain must not write task-specific state to self,
        # so y is checked against a scratch converter store
        converter_store_y = self._converter_store_y
        self._converter_store_y = {}
        try:
            y_inner, _, _, y_schema = self._check_y(y, return_to_mtype=True)
        finally:
            self._converter_store_y = converter_store_y

        # pretrain does not support vectorization - pretraining is on
        # all columns of y jointly, so the estimator must support them natively
        if y_schema is not None:
            raise TypeError(
                f"{type(self).__name__}.pretrain does not support automatic "
                "vectorization over columns of y. Pass y with a single column, "
                f"or use a {self.EST_TYPE} that supports multioutput."
            )

        # convenience conversions to allow user flexibility:
        # if X is 2D array, convert to 3D, if y is Series, convert to numpy
        if y_inner is None:
            X = self._internal_convert(X)
        else:
            X, y_inner = self._internal_convert(X, y_inner)

        X_metadata = self._check_input(
            X, y_inner, return_metadata=self.METADATA_REQ_IN_CHECKS
        )
        # Check this estimator can handle characteristics
        self._check_capabilities(X_metadata)
        # Convert data as dictated by the estimator tags
        X_inner = self._convert_X(X, X_metadata["mtype"])

        return X_inner, y_inner

    def _vectorize(self, methodname, **kwargs):
        """Vectorized/iterated loop over methods of BaseClassifier, BaseRegressor.

        Stores one estimator per loop index.
        """
        # retrieve data arguments
        # y is ``(y_inner, y_schema)``: frame and VectorizedDF
        X = kwargs.pop("X", None)
        y = kwargs.pop("y", None)

        # add some common arguments to kwargs
        kwargs["rowname_default"] = self.EST_TYPE_PLURAL
        kwargs["colname_default"] = self.EST_TYPE_PLURAL
        kwargs["backend"] = self.get_config()["backend:parallel"]
        kwargs["backend_params"] = self.get_config()["backend:parallel:params"]

        if methodname == "fit":
            _, y_schema = y
            self._y_schema = y_schema

            ests_ = self._y_schema.vectorize_est(self, method="clone", **kwargs)
            ests_fit = self._y_schema.vectorize_est(
                ests_,
                method=methodname,
                args={"y": y},
                X=X,
                **kwargs,
            )
            setattr(self, self.VECTORIZATION_ATTR, ests_fit)
            return self
        else:  # methodname == "predict" or methodname == "predict_proba":
            ests_ = getattr(self, self.VECTORIZATION_ATTR)
            y_preds = self._y_schema.vectorize_est(
                ests_,
                method=methodname,
                X=X,
                return_type="list",
                **kwargs,
            )

            y_cols = self._y_metadata["feature_names"]
            return self._concat_y_cols(y_preds, y_cols, methodname)

    def _concat_y_cols(self, y_preds, y_cols, methodname):
        """Concatenate predictions for the single columns of a multioutput y.

        Parameters
        ----------
        y_preds : list of np.ndarray or pd.DataFrame
            predictions, one element per column of y
        y_cols : list
            names of the columns of y
        methodname : str, "predict" or "predict_proba"
            name of the method that returned the predictions

        Returns
        -------
        y_pred : pd.DataFrame
        """
        if isinstance(y_preds[0], np.ndarray):
            y_preds_df = [pd.DataFrame(y_pred) for y_pred in y_preds]
            y_pred = pd.concat(y_preds_df, axis=1, keys=y_cols)
            if methodname == "predict":
                # to avoid column MultiIndex with duplicated label
                y_pred.columns = y_cols
        else:  # pd.DataFrame
            y_pred = pd.concat(y_preds, axis=1, keys=y_cols)

        return y_pred

    def _fit_predict_boilerplate(
        self,
        X,
        y,
        cv,
        change_state,
        method,
        return_type="single_y_pred",
    ):
        """Boilerplate logic for fit_predict and fit_predict_proba."""
        from sklearn.model_selection import KFold

        from sktime.datatypes import convert

        if isinstance(cv, Integral):
            random_state = getattr(self, "random_state", None)
            cv = KFold(cv, random_state=random_state, shuffle=True)

        if change_state:
            # discard task-specific fitted state while retaining pretrained state
            self._reset_at("pretrained")
            est = self
        else:
            est = self.clone()

        if cv is None:
            return getattr(est.fit(X, y), method)(X)
        elif change_state:
            self.fit(X, y)

        # we now know that cv is an sklearn splitter
        # if change_state=False, est is a clone, so _check_y does not write to self
        _, y_metadata = est._check_y(y)
        y_mtype = y_metadata["mtype"]
        y_uni = y_metadata["is_univariate"]
        if y_uni:
            y = convert(y, from_type=y_mtype, to_type="numpy1D", as_scitype="Table")

        X = self._internal_convert(X)
        X_metadata = self._check_input(
            X, y, return_metadata=self.METADATA_REQ_IN_CHECKS
        )
        X_mtype = X_metadata["mtype"]
        # Check this estimator can handle characteristics
        self._check_capabilities(X_metadata)

        # Convert data to format easily usable for applying cv
        if isinstance(X, np.ndarray):
            X = convert(
                X,
                from_type=X_mtype,
                to_type="numpy3D",
                as_scitype="Panel",
                store_behaviour="freeze",
            )
        else:
            X = convert(
                X,
                from_type=X_mtype,
                to_type=["pd-multiindex", "nested_univ"],
                as_scitype="Panel",
                store_behaviour="freeze",
            )

        if isinstance(X, pd.DataFrame) and isinstance(X.index, pd.MultiIndex):
            X_ix = X.index.get_level_values(0).unique()
        else:
            X_ix = np.arange(len(X))

        # stratified splitters require y
        splits = list(cv.split(X_ix, y))

        if y_uni or self.get_tag("capability:multioutput"):
            y_preds = self._fit_predict_splits(X, y, splits, method)
        else:
            # loop over the columns of y, output has the same format as in predict
            y_df = convert(
                y, from_type=y_mtype, to_type="pd_DataFrame_Table", as_scitype="Table"
            )
            y_preds_cols = [
                self._fit_predict_splits(X, y_df.iloc[:, i].to_numpy(), splits, method)
                for i in range(y_df.shape[1])
            ]
            y_cols = y_metadata["feature_names"]
            y_preds = [
                self._concat_y_cols(y_preds_split, y_cols, method)
                for y_preds_split in zip(*y_preds_cols)
            ]

        if return_type == "single_y_pred":
            return self._pool(y_preds, [tt_idx for _, tt_idx in splits], y)
        else:
            return y_preds

    def _fit_predict_splits(self, X, y, splits, method):
        """Fit to the training fold and predict the test fold, for each split.

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            see ``_subset`` for the supported types
        y : 1D np.ndarray, or multioutput y of type supported by ``_subset``
        splits : list of tuple of np.ndarray
            integer indices of training and test instances
        method : str, "predict" or "predict_proba"

        Returns
        -------
        y_preds : list of np.ndarray or pd.DataFrame
            predictions for the test folds, one element per split
            for ``predict_proba``, columns are all classes in ``y``
        """
        y_preds = []
        for tr_idx, tt_idx in splits:
            X_train = self._subset(X, tr_idx)
            X_test = self._subset(X, tt_idx)
            y_train = self._subset(y, tr_idx)
            fitted_est = self.clone().fit(X_train, y_train)
            y_pred = getattr(fitted_est, method)(X_test)

            if method == "predict_proba":
                y_pred = self._add_missing_classes(y_pred, y_train, y)

            y_preds.append(y_pred)

        return y_preds

    def _add_missing_classes(self, y_proba, y_train, y):
        """Add probability zero for the classes which are not in the training fold.

        Parameters
        ----------
        y_proba : np.ndarray, or pd.DataFrame if y is multioutput
            output of ``predict_proba``, columns are the classes in y_train
        y_train : 1D np.ndarray, or multioutput y of type supported by ``_subset``
            class labels of the training fold
        y : same type as y_train
            class labels of all instances

        Returns
        -------
        y_proba : same type as y_proba
            columns are the classes in y
        """
        if np.ndim(y) == 2:
            # upper column level of y_proba is the column of y, lower level the class
            y_train, y = np.asarray(y_train), np.asarray(y)
            y_cols = y_proba.columns.unique(0)
            y_probas = [
                self._add_missing_classes(
                    y_proba[col].to_numpy(), y_train[:, i], y[:, i]
                )
                for i, col in enumerate(y_cols)
            ]
            return self._concat_y_cols(y_probas, y_cols, "predict_proba")

        in_train = np.isin(np.unique(y), y_train)
        if in_train.all():
            return y_proba
        y_proba_all = np.zeros((len(y_proba), len(in_train)))
        y_proba_all[:, in_train] = y_proba
        return y_proba_all

    def _subset(self, obj, ix):
        """Subset input data by ix, for use in fit_predict_boilerplate.

        Parameters
        ----------
        obj : pd.DataFrame or np.ndarray
            if pd.DataFrame, instance index = first level of pd.MultiIndex
            if np.ndarray, instance index = 0-th axis
        ix : sklearn splitter index, e.g., ix, _ from KFold.split(X)

        Returns
        -------
        obj_ix : obj subset by ix
        """
        if isinstance(obj, np.ndarray):
            return obj[ix]
        if not isinstance(obj, (pd.DataFrame, pd.Series)):
            raise ValueError("obj must be a pd.DataFrame, pd.Series, or np.ndarray")
        if not isinstance(obj.index, pd.MultiIndex):
            return obj.iloc[ix]
        else:
            ix_loc = obj.index.get_level_values(0).unique()[ix]
            return obj.loc[ix_loc]

    def _pool(self, y_preds, tt_ixx, y):
        """Pool predictions from cv splits, for use in fit_predict_boilerplate.

        Parameters
        ----------
        y_preds : list of np.ndarray or pd.DataFrame
            list of predictions from cv splits
        tt_ixx : list of np.ndarray
            list of integer test indices from cv splits
        y : np.ndarray, pd.DataFrame, or pd.Series
            y passed to fit_predict_boilerplate, determines length and index

        Returns
        -------
        y_pred : np.ndarray or pd.DataFrame, pooled predictions
            instances which are not in any test fold are marked by -1
        """
        ix = np.concatenate(tt_ixx)
        is_pandas = isinstance(y_preds[0], pd.DataFrame)

        # instances which are not in any test fold are marked by -1
        ix_missing = np.setdiff1d(np.arange(len(y)), ix)
        if len(ix_missing) > 0:
            sh = (len(ix_missing), *y_preds[0].shape[1:])
            missing = np.full(sh, -1, dtype="int8")
            if is_pandas:
                missing = pd.DataFrame(missing, columns=y_preds[0].columns)
            y_preds = [*y_preds, missing]
            ix = np.concatenate([ix, ix_missing])

        # for each instance in y, location of the last prediction for it
        loc = np.empty(len(y), dtype=int)
        loc[ix] = np.arange(len(ix))

        if is_pandas:
            y_pred = pd.concat(y_preds).iloc[loc]
            y_pred.index = getattr(y, "index", pd.RangeIndex(len(y)))
        else:
            y_pred = np.concatenate(y_preds)[loc]
        return y_pred

    def _check_convert_X_for_predict(self, X):
        """Input checks, capability checks, repeated in all predict/score methods.

        Parameters
        ----------
        X : any object (to check/convert)
            should be of a supported Panel mtype or 2D numpy.ndarray

        Returns
        -------
        X: an object of a supported Panel mtype, numpy3D if X was a 2D numpy.ndarray

        Raises
        ------
        ValueError if X is of invalid input data type, or there is not enough data
        ValueError if the capabilities in self._tags do not handle the data.
        """
        X = self._internal_convert(X)
        X_metadata = self._check_input(X, return_metadata=self.METADATA_REQ_IN_CHECKS)
        X_mtype = X_metadata["mtype"]
        # Check that estimator can handle characteristics
        self._check_capabilities(X_metadata)
        # Convert data as dictated by the estimator tags
        X = self._convert_X(X, X_mtype=X_mtype)

        return X

    def _check_capabilities(self, X_metadata):
        """Check whether this estimator can handle the data characteristics.

        Parameters
        ----------
        missing : boolean, does the data passed to fit contain missing values?
        multivariate : boolean, does the data passed to fit contain missing values?
        unequal : boolea, do the time series passed to fit have variable lengths?

        Raises
        ------
        ValueError if the capabilities in self._tags do not handle the data.
        """
        missing = X_metadata["has_nans"]
        multivariate = not X_metadata["is_univariate"]
        unequal = not X_metadata["is_equal_length"]

        allow_multivariate = self.get_tag("capability:multivariate")
        allow_missing = self.get_tag("capability:missing_values")
        allow_unequal = self.get_tag("capability:unequal_length")

        self_name = type(self).__name__

        # identify problems, mismatch of capability and inputs
        problems = []
        if missing and not allow_missing:
            problems += ["missing values"]
        if multivariate and not allow_multivariate:
            problems += ["multivariate series"]
        if unequal and not allow_unequal:
            problems += ["unequal length series"]

        # construct error message
        problems_and = " and ".join(problems)
        problems_or = " or ".join(problems)
        msg = (
            f"Data seen by {self_name} instance has {problems_and}, "
            f"but this {self_name} instance cannot handle {problems_or}. "
            f"Calls with {problems_or} may result in error or unreliable results."
        )

        # raise exception or warning with message
        # if self is composite, raise a warning, since passing could be fine
        #   see discussion in PR 2366 why
        if len(problems) > 0:
            if self.is_composite():
                warn(msg, obj=self)
            else:
                raise ValueError(msg)

    def _convert_X(self, X, X_mtype):
        """Convert equal length series from DataFrame to numpy array or vice versa.

        Parameters
        ----------
        X : input data for the estimator, any Panel mtype
        X_mtype : str, a Panel mtype string, e.g., "pd_multiindex", "numpy3D"

        Returns
        -------
        X : input X converted to type in "X_inner_mtype" tag
            usually a pd.DataFrame (nested) or 3D np.ndarray
            Checked and possibly converted input data
        """
        from sktime.datatypes import convert

        inner_type = self.get_tag("X_inner_mtype")
        # convert pd.DataFrame
        X = convert(
            X,
            from_type=X_mtype,
            to_type=inner_type,
            as_scitype="Panel",
        )
        return X

    def _check_y(self, y=None, return_to_mtype=False):
        """Check and coerce X/y for fit/transform functions.

        Parameters
        ----------
        y : pd.DataFrame, pd.Series or np.ndarray
        return_to_mtype : bool
            whether to return the mtype of y output and the converted data

        Returns
        -------
        y_inner : object of sktime compatible time series type
            can be Series, Panel, Hierarchical
            converted y, or the pandas frame when vectorized
        y_metadata : dict
            metadata of y, returned by check_is_scitype
        y_mtype : str, only returned if return_to_mtype=True
            mtype of y_inner, after convert
        y_schema : VectorizedDF or None, only returned if return_to_mtype=True
            VectorizedDF of y when vectorized. None otherwise.
        """
        from sktime.datatypes import (
            MTYPE_LIST_TABLE,
            check_is_error_msg,
            check_is_scitype,
            convert,
            prepare_VectorizedDF,
        )
        from sktime.datatypes._dtypekind import DtypeKind

        if y is None:
            if return_to_mtype:
                return None, None, None, None
            else:
                return None, None

        capa_multioutput = self.get_tag("capability:multioutput")
        y_inner_mtype = self.get_tag("y_inner_mtype")

        y_metadata_required = ["is_univariate", "feature_names", "feature_kind"]
        y_valid, y_msg, y_metadata = check_is_scitype(
            y, "Table", return_metadata=y_metadata_required
        )

        if not y_valid:
            allowed_msg = (
                f"In {self.TASK}, y must be of a supported type, "
                f"for instance 1D or 2D numpy arrays, pd.DataFrame, or pd.Series. "
                f"Allowed compatible mtype format specifications are:"
                f" {MTYPE_LIST_TABLE} ."
            )
            check_is_error_msg(
                y_msg, var_name="y", allowed_msg=allowed_msg, raise_exception=True
            )

        est_type = self.get_tag("object_type")  # classifier or regressor
        if (
            est_type == "regressor"
            and DtypeKind.CATEGORICAL in y_metadata["feature_kind"]
        ):
            raise TypeError(
                "Regressors do not support categorical features in endogeneous y."
            )

        y_uni = y_metadata["is_univariate"]
        y_mtype = y_metadata["mtype"]

        requires_vectorization = not capa_multioutput and not y_uni

        if requires_vectorization:
            y_df = convert(
                y,
                from_type=y_mtype,
                to_type="pd_DataFrame_Table",
                as_scitype="Table",
                store=self._converter_store_y,
            )
            y_schema, y_inner = prepare_VectorizedDF(
                [y_df],
                iterate_as="Series",
                is_scitype="Panel",
                iterate_cols=True,
                store=self._converter_store_y,
            )
            if return_to_mtype:
                return y_inner, y_metadata, "pd_DataFrame_Table", y_schema
            else:
                return y_inner, y_metadata

        y_inner, y_inner_mtype = convert(
            y,
            from_type=y_mtype,
            to_type=y_inner_mtype,
            as_scitype="Table",
            store=self._converter_store_y,
            return_to_mtype=True,
        )

        if return_to_mtype:
            return y_inner, y_metadata, y_inner_mtype, None
        else:
            return y_inner, y_metadata

    def _get_output_mtype(self, y):
        """Get the mtype of the output y.

        Parameters
        ----------
        y : np.ndarray or pd.DataFrame
            output to convert

        Returns
        -------
        y_mtype : str
            mtype of y
        """
        from sktime.datatypes import check_is_scitype

        y_mtype = check_is_scitype(y, "Table", return_metadata="mtype")
        return y_mtype

    def _convert_output_y(self, y):
        """Convert output y to original format.

        Parameters
        ----------
        y : np.ndarray or pd.DataFrame
            output to convert

        Returns
        -------
        y : np.ndarray or pd.DataFrame
        """
        from sktime.datatypes import convert

        # for consistency with legacy behaviour:
        # output is coerced to numpy1D in case of univariate output
        if not self._y_metadata["is_univariate"]:
            output_mtype = self._y_metadata["mtype"]
            converter_store = self._converter_store_y
        else:
            output_mtype = "numpy1D"
            converter_store = None

        # inner return mtype is what we convert from
        # special treatment for 1D numpy array
        # this can be returned in composites due to
        # current downwards compatible choice "1D return is always numpy"
        if isinstance(y, np.ndarray) and y.ndim == 1:
            inner_return_mtype = "numpy1D"
        else:
            inner_return_mtype = self._y_inner_mtype

        y = convert(
            y,
            from_type=inner_return_mtype,
            to_type=output_mtype,
            as_scitype="Table",
            store=converter_store,
            store_behaviour="freeze",
        )
        return y

    def _check_input(self, X, y=None, enforce_min_instances=1, return_metadata=True):
        """Check whether input X and y are valid formats with minimum data.

        Raises a ValueError if the input is not valid.

        Parameters
        ----------
        X : check whether conformant with any sktime Panel mtype specification
        y : check whether a pd.Series or np.array
        enforce_min_instances : int, optional (default=1)
            check there are a minimum number of instances.
        return_metadata : bool, str, or list of str
            metadata fields to return with X_metadata, input to check_is_scitype

        Returns
        -------
        metadata : dict with metadata for X returned by datatypes.check_is_scitype

        Raises
        ------
        ValueError
            If y or X is invalid input data type, or there is not enough data
        """
        from sktime.datatypes import (
            MTYPE_LIST_PANEL,
            check_is_error_msg,
            check_is_scitype,
        )
        from sktime.datatypes._dtypekind import DtypeKind

        # Check X is valid input type and recover the data characteristics
        X_valid, msg, X_metadata = check_is_scitype(
            X, scitype="Panel", return_metadata=return_metadata
        )

        # raise informative error message if X is in wrong format
        allowed_msg = (
            f"Allowed scitypes for {self.EST_TYPE_PLURAL} are Panel mtypes, "
            f"for instance a pandas.DataFrame with MultiIndex and last(-1) "
            f"level an sktime compatible time index. "
            f"Allowed compatible mtype format specifications are: {MTYPE_LIST_PANEL} ."
        )
        if not X_valid:
            check_is_error_msg(
                msg, var_name="X", allowed_msg=allowed_msg, raise_exception=True
            )

        est_type = self.get_tag("object_type")  # classifier or regressor
        if DtypeKind.CATEGORICAL in X_metadata["feature_kind"] and not self.get_tag(
            "capability:categorical_in_X"
        ):
            raise TypeError(
                f"{est_type}s do not support categorical features in exogenous X."
            )

        n_cases = X_metadata["n_instances"]
        if n_cases < enforce_min_instances:
            raise ValueError(
                f"Minimum number of cases required is {enforce_min_instances} but X "
                f"has : {n_cases}"
            )

        # Check y if passed
        if y is not None:
            # Check y valid input
            if not isinstance(y, (pd.Series, pd.DataFrame, np.ndarray)):
                raise ValueError(
                    "y must be a np.array or a pd.Series or pd.DataFrame, but found ",
                    f"type: {type(y)}",
                )
            # Check matching number of labels
            n_labels = y.shape[0]
            if n_cases != n_labels:
                raise ValueError(
                    f"Mismatch in number of cases. Number in X = {n_cases} nos in y = "
                    f"{n_labels}"
                )
            if isinstance(y, np.ndarray):
                if y.ndim > 2:
                    raise ValueError(
                        f"np.ndarray y must be 1-dimensional or 2-dimensional, "
                        f"but found {y.ndim} dimensions"
                    )
            # warn if only a single class label is seen
            # this should not raise exception since this can occur by train subsampling
            if len(np.unique(y)) == 1:
                warn(
                    "only single label seen in y passed to "
                    f"fit of {self.EST_TYPE} {type(self).__name__}",
                    obj=self,
                )

        return X_metadata

    def _internal_convert(self, X, y=None):
        """Convert X and y if necessary as a user convenience.

        Convert X to a 3D numpy array if already a 2D and convert y into an 1D numpy
        array if passed as a Series.

        Parameters
        ----------
        X : an object of a supported Panel mtype, or 2D numpy.ndarray
        y : np.ndarray or pd.Series

        Returns
        -------
        X: an object of a supported Panel mtype, numpy3D if X was a 2D numpy.ndarray
        y: np.ndarray
        """
        if isinstance(X, np.ndarray):
            # Temporary fix to insist on 3D numpy. For univariate problems,
            # most panel estimators simply convert back to 2D. This squeezing should be
            # done here, but touches a lot of files, so will get this to work first.
            if X.ndim == 2:
                X = X.reshape(X.shape[0], 1, X.shape[1])
        if y is None:
            return X
        return X, y

    def _pretrain(self, X, y=None):
        """Pretrain estimator on a collection of time series, first pretraining batch.

        private _pretrain containing the core logic, called from pretrain

        Writes to self:
            Sets pretrained model attributes ending in "_".

        Parameters
        ----------
        X : guaranteed to be of a type in self.get_tag("X_inner_mtype")
            if self.get_tag("X_inner_mtype") = "numpy3D":
                3D np.ndarray of shape = [n_instances, n_dimensions, series_length]
            if self.get_tag("X_inner_mtype") = "pd-multiindex":
                pd.DataFrame with columns = variables,
                index = pd.MultiIndex with first level = instance indices,
                second level = time indices
            for list of other mtypes, see datatypes.SCITYPE_REGISTER
            for specifications, see examples/AA_datatypes_and_datasets.ipynb
        y : guaranteed to be of a type in self.get_tag("y_inner_mtype"), or None
            labels or target values of the pretraining task,
            None if pretrain was called without y

        Returns
        -------
        self : reference to self
        """
        # the default simply discards the data, i.e., no pretraining happens
        return self

    def _pretrain_update(self, X, y=None):
        """Pretrain estimator on a collection of time series, if already pretrained.

        private _pretrain_update containing the core logic, called from pretrain

        Writes to self:
            Updates pretrained model attributes ending in "_".

        Parameters
        ----------
        X : guaranteed to be of a type in self.get_tag("X_inner_mtype")
            see ``_pretrain``
        y : guaranteed to be of a type in self.get_tag("y_inner_mtype"), or None
            see ``_pretrain``

        Returns
        -------
        self : reference to self
        """
        # the default calls _pretrain
        return self._pretrain(X=X, y=y)
