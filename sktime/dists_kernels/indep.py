"""Wrappers to convert distance to kernel or kernel to distance."""

__author__ = ["fkiraly", "shubham5080"]

import numpy as np

from sktime.dists_kernels.base import BasePairwiseTransformerPanel

# df-list (ragged-capable, label preserving) first, nested_univ dropped (#10716)
SUPPORTED_MTYPES = ["df-list", "pd-multiindex"]


class IndepDist(BasePairwiseTransformerPanel):
    r"""Variable-wise aggregate of multivariate kernel or distance function.

    A common baseline method to turn a univariate time series distance or kernel
    into a multivariate time series distance or kernel.

    Also sometimes known as "independent distance" in the special case where ``aggfun``
    is the sum or mean and the pairwise transformer is a time series distance.

    Formal details (for real valued objects, mixed typed rows in analogy):
    Let :math:`d: \mathbb{R}^n \times \mathbb{R}^n\rightarrow \mathbb{R}`
    be the pairwise function in ``dist``, when applied to univariate series of length
    :math:`n`.
    This class represents the pairwise function
    :math:`d_g: \mathbb{R}^{n\times D} \times \mathbb{R}^{n\times D}\rightarrow
    \mathbb{R}`
    defined as :math:`d_g(x, y) := g(d(x_1, y_1), \dots, d(x_D, y_D))`,
    where :math:`x_i`, :math:`y_i` denote the :math:`i`-th column,
    and :math:`x`, ``:math:``y` are interpreted as multivariate time series with
    :math:`D` variables, and where :math:`g` is a function
    :math:`g: \mathbb{R}^D\times \mathbb{R}^D \rightarrow \mathbb{R}`,
    representing the input ``aggfun``.

    In particular, if ``aggfun="sum"`` (or default), then
    :math:`g(x) = \sum_{i=1}^D x_i`, and
    :math:`d_g(x, y) := \sum_{i=1}^D d(x_i, y_i)`,
    which corresponds to the usual terminology "independent distance".

    Parameters
    ----------
    dist : pairwise transformer of BasePairwiseTransformer scitype, or
        callable np.ndarray (n_samples, nd) x (n_samples, nd) -> (n_samples x n_samples)
    aggfun : optional, str or callable np.ndarray (m, nd, nd) -> (nd, nd)
        aggregation function over the variables, :math:`g` above
        "sum" = np.sum = default
        "mean" = np.mean
        "median" = np.median
        "max" = np.max
        "min" = np.min
        when starting with a function (m) -> scalar, use np.apply_along_axis
        to create a function (m, nd, nd) -> (nd, nd) and pass that as ``aggfun``

    Examples
    --------
    >>> from sktime.dists_kernels.indep import IndepDist
    >>> from sktime.dists_kernels.dtw import DtwDist
    >>>
    >>> dist = IndepDist(DtwDist())
    """  # noqa: E501

    _tags = {
        # packaging info
        # --------------
        "authors": ["fkiraly", "shubham5080"],
        # estimator type
        # --------------
        "X_inner_mtype": SUPPORTED_MTYPES,
        "capability:missing_values": True,  # can estimator handle missing data?
        "capability:multivariate": True,  # can estimator handle multivariate data?
        "capability:unequal_length": True,  # can dist handle unequal length panels?
        # CI and test flags
        # -----------------
        "tests:core": True,  # should tests be triggered by framework changes?
    }

    def __init__(self, dist, aggfun=None):
        self.dist = dist
        self.aggfun = aggfun

        super().__init__()

        # set property tags based on tags of components
        missing = True
        unequal = True
        if isinstance(dist, BasePairwiseTransformerPanel):
            missing = missing and dist.get_tag("capability:missing_values")
            unequal = unequal and dist.get_tag("capability:unequal_length")
            pw_type = unequal = unequal and dist.get_tag("pwtrafo_type")

        tag_dict = {
            "capability:missing_values": missing,
            "capability:unequal_length": unequal,
            "pwtrafo_type": pw_type,
        }

        self.set_tags(**tag_dict)

        aggfun_dict = {
            "mean": np.mean,
            "sum": np.sum,
            "max": np.max,
            "min": np.min,
            "median": np.median,
        }
        if aggfun is None:
            self._aggfun = np.mean
        elif isinstance(aggfun, str):
            if aggfun not in aggfun_dict.keys():
                msg = (
                    f"error in IndepDist, aggfun must be callable or one of the "
                    f"strings {aggfun_dict.keys()}, but found {aggfun}"
                )
                raise ValueError(msg)
            self._aggfun = aggfun_dict[aggfun]
        else:
            self._aggfun = aggfun

    def _pairwise_panel_x_check(self, X, var_name="X"):
        """Coerce Panel input, keeping nested and already-supported mtypes.

        Nested input is left nested so each variable can be selected by column
        before the wrapped distance converts that univariate panel. Supported
        ``df-list`` and ``pd-multiindex`` inputs are returned unchanged.
        """
        from sktime.datatypes import check_is_scitype, convert_to, mtype
        from sktime.datatypes._dtypekind import DtypeKind
        from sktime.datatypes._series_as_panel import convert_Series_to_Panel

        check_res = check_is_scitype(
            X, ["Series", "Panel"], return_metadata=["feature_kind"], var_name=var_name
        )
        X_valid = check_res[0]
        metadata = check_res[2]

        if not X_valid:
            raise TypeError(
                "X and X2 must be in an sktime compatible format, "
                "of scitype Series or Panel, "
                "for instance a pandas.DataFrame with sktime compatible time indices, "
                "or with MultiIndex and last(-1) level an sktime compatible time index."
                " See the data format tutorial examples/AA_datatypes_and_datasets.ipynb"
            )

        if DtypeKind.CATEGORICAL in metadata["feature_kind"]:
            raise TypeError(
                "Pairwise transformers do not support categorical features in "
                f"{var_name}."
            )

        X_scitype = metadata["scitype"]
        if X_scitype == "Series":
            X = convert_Series_to_Panel(X)
        elif X_scitype != "Panel":
            raise RuntimeError("Unexpected error in check_is_scitype, check validity")

        inner = self.get_tag("X_inner_mtype")
        mt = mtype(X, as_scitype="Panel")
        if mt in inner or mt == "nested_univ":
            return X
        return convert_to(X, to_type=inner, as_scitype="Panel")

    def _transform(self, X, X2=None):
        """Compute distance/kernel matrix.

        private _transform containing core logic, called from public transform

        Parameters
        ----------
        X: sktime Panel data container
            ``df-list`` (list of DataFrames) or ``pd-multiindex`` DataFrame
        X2: sktime Panel data container

        Returns
        -------
        distmat: np.array of shape [n, m]
            (i,j)-th entry contains distance/kernel between X[i] and X2[j]
        """
        dist = self.dist
        aggfun = self._aggfun
        # df-list instances may expose different variable sets; align to the union
        X = _align_variables(X, X2)
        if X2 is not None:
            X2 = _align_variables(X2, X)
        X_cols = _variable_names(X)
        X2_cols = None if X2 is None else _variable_names(X2)
        # numpy panels become var_0/var_1; pair those with named columns by position.
        # If both sides share the same names, keep label alignment even if order differs.
        pair_by_position = (
            X2_cols is not None
            and len(X_cols) == len(X2_cols)
            and set(X_cols) != set(X2_cols)
        )

        mats = []
        for i, col in enumerate(X_cols):
            X_sub = _select_variable(X, col, position=i)
            if X2 is None:
                X2_sub = None
            elif pair_by_position:
                X2_sub = _select_variable(X2, X2_cols[i], position=i)
            else:
                X2_sub = _select_variable(X2, col, position=i)
            mats.append(dist.transform(X_sub, X2_sub))

        if isinstance(self.aggfun, str) or self.aggfun is None:
            distmat = aggfun(mats, axis=0)
        else:
            distmat = aggfun(mats)
        return distmat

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
        params : dict or list of dict, default={}
            Parameters to create testing instances of the class.
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``.
        """
        from sktime.dists_kernels.dtw import DtwDist

        params1 = {"dist": DtwDist()}
        params2 = {"dist": DtwDist(), "aggfun": "median"}
        params3 = {"dist": DtwDist(), "aggfun": _testfun}

        return [params1, params2, params3]


def _testfun(x):
    return np.mean(x, axis=0)


def _align_variables(X, other=None):
    """Reindex df-list frames to the union of variable names.

    Missing variables are added as NaN columns. Unequal lengths and existing
    NaN observations are preserved.
    """
    if not isinstance(X, list):
        return X
    cols = []
    for frame in list(X) + (list(other) if isinstance(other, list) else []):
        for col in frame.columns:
            if col not in cols:
                cols.append(col)
    return [frame.reindex(columns=cols) for frame in X]


def _variable_names(X):
    """Return variable names of a ``df-list``, nested, or ``pd-multiindex`` panel."""
    if isinstance(X, list):
        cols = []
        for frame in X:
            for col in frame.columns:
                if col not in cols:
                    cols.append(col)
        return cols
    return list(X.columns)


def _select_variable(X, col, position=None):
    """Select variable ``col`` by name without dropping original missing values.

    If ``col`` is absent, fall back to ``position`` so unlabeled NumPy panels
    still pair with named DataFrame columns.
    """
    if isinstance(X, list):
        out = []
        for frame in X:
            if col in frame.columns:
                out.append(frame[[col]])
            elif position is not None and position < frame.shape[1]:
                out.append(frame.iloc[:, [position]])
            else:
                raise KeyError(col)
        return out
    cols = list(X.columns)
    if col in cols:
        use = col
    elif position is not None and position < len(cols):
        use = cols[position]
    else:
        raise KeyError(col)
    return X.loc[:, [use]] if hasattr(X.index, "levels") else X[[use]]
