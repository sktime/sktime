"""Interface module to scipy.

Interface module to scipy.spatial's pairwise distance function cdist     exposes
parameters as scikit-learn hyper-parameters
"""

__author__ = ["fkiraly"]

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from sktime.dists_kernels.base import BasePairwiseTransformer


def _select_weights(weights, mask):
    """Select the entries of 1D weights where mask is True, if lengths agree."""
    if np.ndim(weights) == 1 and len(weights) == len(mask):
        return np.asarray(weights)[mask]
    return weights


def _shared_names(columns, columns2):
    """Return masks of the names in columns and columns2 that occur in both."""
    if columns.nlevels != columns2.nlevels:
        return np.zeros(len(columns), bool), np.zeros(len(columns2), bool)
    # object dtype, so that values of different types are not coerced to match
    columns, columns2 = columns.astype(object), columns2.astype(object)
    return columns.isin(columns2), columns2.isin(columns)


class ScipyDist(BasePairwiseTransformer):
    """Interface to scipy distances.

    computes pairwise distances using scipy.spatial.distance.cdist
        includes Euclidean distance and p-norm (Minkowski) distance
            note: weighted distances are not supported

    Parameters
    ----------
    metric : string or function, as in cdist; default = ``euclidean``
        if string, one of: ``braycurtis``, ``canberra``, ``chebyshev``, ``cityblock``,
            ``correlation``, ``cosine``, ``dice``, ``euclidean``, ``hamming``,
            ``jaccard``, ``jensenshannon``,
            ``kulsinski`` (< scipy 1.11) or ``kulczynski1`` (scipy >=1.11, <1.17),
            ``mahalanobis``, ``matching``, ``minkowski``,
            ``rogerstanimoto``, ``russellrao``, ``seuclidean``, ``sokalmichener``,
            ``sokalsneath``, ``sqeuclidean``, ``yule``
        if function, should have signature 1D-np.array x 1D-np.array -> float
    p:  if metric=``minkowski``, the ``p`` in ``p-norm``, otherwise irrelevant
    colalign : string, one of ``intersect`` (default), ``force-align``, ``none``
        controls column alignment if X, X2 passed in fit are pd.DataFrame
        columns between X and X2 are aligned via column names.

        if ``intersect``, distance is computed on columns occurring both in X and X2,
            other columns are discarded; column ordering in X2 is copied from X;
            if no column occurs in both, columns are matched by position
        if ``force-align``, raises an error if the set of columns in X, X2 differs;
            column ordering in X2 is copied from X
        if ``none``, X and X2 are passed through unmodified (no columns are aligned)
            note: this will potentially align "non-matching" columns
    var_weights : 1D np.array of float or None, default=None
        weight/scaling vector applied to variables in X/X2
        before being passed to cdist, i-th col of X/X2 is multiplied by var_weights[i]
        if None, equivalent to all-ones vector
    metric_kwargs : dict, optional, default=None
        any kwargs passed to the metric in addition, i.e., to the function cdist
        common kwargs: ``w`` : array-like, same length as X.columns, weights for metric
        refer to scipy.spatial.distance.dist for a documentation of other extra kwargs

    Examples
    --------
    >>> import pandas as pd
    >>> from sktime.dists_kernels.scipy_dist import ScipyDist
    >>> X = pd.DataFrame({"a": [0.0, 3.0], "b": [0.0, 4.0]})
    >>> dist = ScipyDist()
    >>> distmat = dist(X, X[["b", "a"]])  # columns are matched by name
    >>> distmat.tolist()
    [[0.0, 5.0], [5.0, 0.0]]
    """

    _tags = {
        "authors": "fkiraly",
        "symmetric": True,  # all the distances are symmetric
        # data frames are passed on unconverted, colalign needs the column names
        "X_inner_mtype": ["pd_DataFrame_Table", "numpy2D"],
    }

    def __init__(
        self,
        metric="euclidean",
        p=2,
        colalign="intersect",
        var_weights=None,
        metric_kwargs=None,
    ):
        self.metric = metric
        self.p = p
        self.colalign = colalign
        self.var_weights = var_weights
        self.metric_kwargs = metric_kwargs

        super().__init__()

        # weights refer to the columns of X, so with columns in another order in X2
        # the distance depends on which of the two is X
        by_position = {"w", "V", "VI"}.intersection(metric_kwargs or {})
        if colalign != "none" and (var_weights is not None or by_position):
            self.set_tags(**{"symmetric": False})

    def _transform(self, X, X2=None):
        """Compute distance/kernel matrix.

            Core logic

        Behaviour: returns pairwise distance/kernel matrix
            between samples in X and X2
                if X2 is not passed, is equal to X
                if X and X2 are pd.DataFrame, columns are aligned as per colalign

        Parameters
        ----------
        X: pd.DataFrame of length n, or 2D np.array with n rows
        X2: pd.DataFrame of length m, or 2D np.array with m rows, optional
            default X2 = X

        Returns
        -------
        distmat: np.array of shape [n, m]
            (i,j)-th entry contains distance/kernel between X.iloc[i] and X2.iloc[j]
        """
        p = self.p
        metric = self.metric
        var_weights = self.var_weights
        metric_kwargs = self.metric_kwargs
        if metric_kwargs is None:
            metric_kwargs = {}
        both_df = isinstance(X, pd.DataFrame) and isinstance(X2, pd.DataFrame)
        if both_df and not X.columns.equals(X2.columns):
            if self.colalign not in ["intersect", "force-align", "none"]:
                raise ValueError("colalign must be one of intersect, force-align, none")
        if both_df and self.colalign != "none" and not X.columns.equals(X2.columns):
            in_X2, in_X = _shared_names(X.columns, X2.columns)
            if self.colalign == "force-align" and not (in_X2.all() and in_X.all()):
                raise ValueError("X and X2 have different columns")
            if in_X2.any():
                X = X.loc[:, in_X2]
                X2 = X2.loc[:, in_X]
                if not (X.columns.is_unique and X2.columns.is_unique):
                    raise ValueError(
                        "column names must be unique to align the columns of X and X2, "
                        "use colalign='none' to match columns by position"
                    )
                names, names2 = X.columns.astype(object), X2.columns.astype(object)
                X2 = X2.iloc[:, names2.get_indexer(names)]
                # weights refer to the columns of X before the selection
                var_weights = _select_weights(var_weights, in_X2)
                if "w" in metric_kwargs:
                    w = _select_weights(metric_kwargs["w"], in_X2)
                    metric_kwargs = {**metric_kwargs, "w": w}
                if isinstance(metric, str) and "V" in metric_kwargs:
                    V = _select_weights(metric_kwargs["V"], in_X2)
                    metric_kwargs = {**metric_kwargs, "V": V}
                VI = metric_kwargs.get("VI")
                if isinstance(metric, str) and VI is not None:
                    if np.shape(VI) != (X.shape[1], X.shape[1]):
                        raise ValueError(
                            "VI must have one row and one column for each column that "
                            f"occurs in both X and X2, here {X.shape[1]}"
                        )
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()

        if isinstance(X2, pd.DataFrame):
            X2 = X2.to_numpy()

        if np.ndim(var_weights) == 1:
            var_weights = np.asarray(var_weights)
            if len(var_weights) == X.shape[1] == X2.shape[1]:
                X = var_weights * X
                X2 = var_weights * X2
            else:
                raise ValueError(
                    "weights vector length must be equal to X and X2 number of columns"
                )

        if metric == "minkowski" and "p" not in metric_kwargs.keys():
            distmat = cdist(XA=X, XB=X2, metric=metric, p=p, **metric_kwargs)
        else:
            distmat = cdist(XA=X, XB=X2, metric=metric, **metric_kwargs)

        return distmat

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.
            There are currently no reserved values for distance/kernel transformers.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        # default settings
        params1 = {}

        # using kwargs
        params2 = {"metric": "minkowski", "p": 3, "colalign": "intersect"}
        params3 = {"metric": "euclidean", "colalign": "force-align"}

        return [params1, params2, params3]
