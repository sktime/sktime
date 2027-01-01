# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Kinematic transformers."""

__author__ = ["fkiraly"]

import numpy as np
import pandas as pd

from sktime.transformations.base import BaseTransformer


class KinematicFeatures(BaseTransformer):
    r"""Kinematic feature transformer - velocity, acceleration, curvature.

    Takes a discrete N-dimensional space curve, N>=1, and computes
    a selection of kinematic features.

    For noisy time series, is strongly recommended to pipeline this with
    ``KalmanFilterTransformerPK`` or ``KalmanFilterTransformerFP`` (prior),
    or other smoothing or trajectory fitting transformers,
    as this transformer does not carry out its own smoothing.

    For min/max/quantiles of velocity etc, pipeline with ``SummaryTransformer`` (post).

    For a time series input :math:`x(t)`, observed at discrete times,
    this transformer computes (when selected) discretized versions of:

    * ``"v"`` - vector of velocity: :math:`\vec{v}(t) := \Delta x(t)`
    * ``"v_abs"`` - absolute velocity: :math:`v(t) := \left| \Delta x(t) \right|`
    * ``"a"`` - vector of velocity: :math:`\vec{a}(t) := \Delta \Delta x(t)`
    * ``"a_abs"`` - absolute velocity: :math:`a(t) := \left| \Delta \Delta x(t) \right|`
    * ``"curv"`` - curvature: :math:`c(t) := \frac{\sqrt{v(t)^2 a(t)^2 - \left\langle
      \vec{v}(t), \vec{a}(t)\right\rangle^2}}{v(t)^3}`

    where :math:`\Delta` denotes first finite differences, that is,
    :math:`\Delta z(t) = z(t) - z(t-1)` for any discrete time series :math:`z(t)`.

    Note: this estimator currently ignores non-equidistant location index,
    and considers only the integer location index.

    Parameters
    ----------
    features : str or list of str, optional, default=["v_abs", "a_abs", "c_abs"]
        list of features to compute, possible features:

        * "v" - vector of velocity
        * "v_abs" - absolute velocity
        * "a" - vector of acceleration
        * "a_abs" - absolute acceleration
        * "curv" - curvature

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sktime.transformations.kinematic import KinematicFeatures

    >>> traj3d = pd.DataFrame(columns=["x", "y", "z"])
    >>> traj3d["x"] = pd.Series(np.sin(np.arange(200)/100))
    >>> traj3d["y"] = pd.Series(np.cos(np.arange(200)/100))
    >>> traj3d["z"] = pd.Series(np.arange(200)/100)

    >>> t = KinematicFeatures()
    >>> Xt = t.fit_transform(traj3d)
    """

    _tags = {
        "authors": ["fkiraly"],
        "scitype:transform-input": "Series",
        "scitype:transform-output": "Series",
        "scitype:instancewise": True,
        "scitype:transform-labels": "None",
        "X_inner_mtype": "pd.DataFrame",
        "y_inner_mtype": "None",
        "capability:multivariate": True,
        "requires_y": False,
        "fit_is_empty": True,
        "capability:inverse_transform": False,
        "capability:unequal_length": True,
        "capability:missing_values": False,
        "capability:categorical_in_X": False,
    }

    # todo: add any hyper-parameters and components to constructor
    def __init__(self, features=None):
        self.features = features
        if features is None:
            self._features = ["v_abs", "a_abs", "curv"]
        elif isinstance(features, str):
            self._features = [features]
        else:
            self._features = features

        super().__init__()

    def _transform(self, X, y=None):
        """Transform X and return a transformed version.

        private _transform containing core logic, called from transform

        Parameters
        ----------
        X : pd.DataFrame
            Data to be transformed
        y : ignored, present for interface compliance

        Returns
        -------
        transformed version of X
        """
        features = self._features
        res = pd.DataFrame()

        def prepend_cols(df, prefix):
            df.columns = [f"{prefix}__{col}" for col in df.columns]
            return df

        def absq_rows(df, col="absq"):
            """Compute DataFrame with one col, absolute value square of rows of df."""
            promote_cols = [
                c
                for c in df.columns
                if isinstance(df[c].dtype, pd.api.extensions.ExtensionDtype)
                and pd.api.types.is_integer_dtype(df[c].dtype)
            ]
            if promote_cols:
                df = df.copy()
                for c in promote_cols:
                    df[c] = df[c].astype("Float64")
            abs_frame = df**2
            # Keep the transposed reduction order used by agg(["sum"], axis=1).
            return abs_frame.T.sum(axis=0).to_frame(name=col)

        def abs_rows(df, col="abs"):
            """Compute DataFrame with single column, absolute value of rows of df."""
            return absq_rows(df, col=col) ** 0.5

        def feature_query(queries):
            """Boolean, whether any of the features in queries is being asked for."""
            if queries is str:
                return queries in features
            else:
                return any([x in features for x in queries])

        def _unsigned_adjacent_diff(s):
            """Compute signed adjacent differences for wide-span uint64/UInt64."""
            prev = s.shift(1)
            valid = s.notna() & prev.notna()
            out = np.full(len(s), np.nan, dtype=np.float64)
            if valid.any():
                curr_v = s[valid].to_numpy(dtype=np.uint64)
                prev_v = prev[valid].to_numpy(dtype=np.uint64)
                ge = curr_v >= prev_v
                diffs = np.empty(len(curr_v), dtype=np.float64)
                diffs[ge] = (curr_v[ge] - prev_v[ge]).astype(np.float64)
                diffs[~ge] = -(prev_v[~ge] - curr_v[~ge]).astype(np.float64)
                out[valid.to_numpy()] = diffs
            return pd.Series(out, index=s.index, name=s.name, dtype="float64")

        def _cast_unsigned_cols(df):
            """Convert unsigned integer columns safely before differencing."""
            unsigned_cols = [
                col
                for col in df.columns
                if pd.api.types.is_unsigned_integer_dtype(df[col].dtype)
            ]
            if not unsigned_cols:
                return df, {}
            df = df.copy()
            wide_diffs = {}
            int64_max = np.iinfo(np.int64).max
            for col in unsigned_cols:
                s = df[col]
                is_ext = isinstance(s.dtype, pd.api.extensions.ExtensionDtype)
                if s.dtype.itemsize < 8:
                    df[col] = s.astype("Int64" if is_ext else "int64")
                else:
                    valid = s.dropna()
                    if valid.empty or valid.max() <= int64_max:
                        df[col] = s.astype("Int64" if is_ext else "int64")
                    else:
                        shifted = s - valid.min()
                        if shifted.dropna().max() <= int64_max:
                            df[col] = shifted.astype("Int64" if is_ext else "int64")
                        else:
                            wide_diffs[col] = _unsigned_adjacent_diff(s)
                            df[col] = s.astype("Float64" if is_ext else "float64")
            return df, wide_diffs

        X, wide_diffs = _cast_unsigned_cols(X)

        diff_frame = None
        if feature_query(["v", "v_abs", "a", "a_abs", "curv"]):
            diff_frame = X.diff()
            for col, col_diff in wide_diffs.items():
                diff_frame[col] = col_diff

        if feature_query(["v", "v_abs", "curv"]):
            v_frame = prepend_cols(diff_frame.copy(), "v")
            if feature_query(["v"]):
                res = pd.concat([res, v_frame], axis=1)
            if feature_query(["v_abs"]):
                vabs_frame = abs_rows(v_frame, "v_abs")
                vabs_frame.iloc[0] = np.nan
                res = pd.concat([res, vabs_frame], axis=1)

        if feature_query(["a", "a_abs", "curv"]):
            a_frame = prepend_cols(diff_frame.diff(), "a")
            if feature_query(["a"]):
                res = pd.concat([res, a_frame], axis=1)
            if feature_query(["a_abs"]):
                aabs_frame = abs_rows(a_frame, "a_abs")
                aabs_frame.iloc[0] = np.nan
                aabs_frame.iloc[1] = np.nan
                res = pd.concat([res, aabs_frame], axis=1)

        if feature_query(["curv"]):
            vsq_frame = absq_rows(v_frame)
            curv_frame = vsq_frame * absq_rows(a_frame)
            curv_arr = curv_frame.values
            cross_term = (v_frame.values * a_frame.values).sum(axis=1) ** 2
            cross_term = cross_term.reshape(-1, 1)
            curv_arr = (curv_arr - cross_term) / (vsq_frame.values**3)
            curv_arr = np.abs(curv_arr) ** 0.5
            curv_frame = pd.DataFrame(curv_arr, columns=["curv"], index=X.index)
            res = pd.concat([res, curv_frame], axis=1)

        return res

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
        params2 = {"features": ["v", "a"]}
        return [params1, params2]
