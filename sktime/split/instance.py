#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Splitter that uses an sklearn splitter to split by instance."""

__author__ = ["fkiraly", "ksharma6"]

__all__ = [
    "InstanceSplitter",
]


import pandas as pd

from sktime.split.base import BaseSplitter
from sktime.utils.multiindex import apply_split


class InstanceSplitter(BaseSplitter):
    r"""Splitter that applies an sklearn instance splitter to a panel of time series.

    For a panel or hierarchical index, the instance key of a row is the tuple
    of all its index levels except the last (time) level. Let
    :math:`(i_0, \ldots, i_{m-1})` be the distinct instance keys, in the order
    in which they first appear in ``y``. The splitter ``cv`` operates on this
    sequence of instance keys.

    If ``cv`` returns ordered training and test instance positions
    :math:`A_k` and :math:`B_k` for fold :math:`k`, the corresponding training
    and test folds concatenate all rows of instance :math:`i_j` for each
    :math:`j` in :math:`A_k` and :math:`B_k`, respectively. Rows within each
    instance retain their order in ``y``. Instances may have different lengths
    and irregular time indices, since each selected instance contributes all
    its observed rows. The split indices refer to the original ``y``.

    The number of folds is determined by ``cv.get_n_splits(instance_index)``.

    Parameters
    ----------
    cv : scikit-learn compatible splitter
        Splitter for the instance index. Its ``split`` and ``get_n_splits``
        methods must accept that index without additional target or group inputs.

    Examples
    --------
    The rows below interleave instances. The first test fold holds out every
    row of instance ``c``, the first key encountered in the index.

    >>> import pandas as pd
    >>> from sklearn.model_selection import KFold
    >>> from sktime.split import InstanceSplitter
    >>>
    >>> index = pd.MultiIndex.from_tuples(
    ...     [("c", 1), ("a", 2), ("c", 4), ("b", 3), ("a", 7), ("c", 9)],
    ...     names=["instance", "time"],
    ... )
    >>> splitter = InstanceSplitter(KFold(n_splits=3))
    >>> splitter.get_n_splits(index)
    3
    >>> [(train.tolist(), test.tolist()) for train, test in splitter.split(index)]
    [([1, 4, 3], [0, 2, 5]), ([0, 2, 5, 3], [1, 4]), ([0, 2, 5, 1, 4], [3])]
    >>> next(splitter.split_loc(index))[1].tolist()
    [('c', 1), ('c', 4), ('c', 9)]
    """

    _tags = {
        "split_hierarchical": True,
        # SameLocSplitter supports hierarchical pandas index
        "split_series_uses": "iloc",
        # iloc is implemented directly
        "split_type": "instance",
    }

    def __init__(self, cv):
        self.cv = cv
        super().__init__()

    def _split(self, y: pd.Index):
        """Generate indices to split data."""
        if not isinstance(y, pd.MultiIndex):
            zeros = [0] * len(y)
            y = pd.MultiIndex.from_arrays([zeros, y])

        inst_ix = y.droplevel(-1).unique()

        for y_train_inst_iloc, y_test_inst_iloc in self.cv.split(inst_ix):
            y_train_iloc = apply_split(y, y_train_inst_iloc)
            y_test_iloc = apply_split(y, y_test_inst_iloc)
            yield y_train_iloc, y_test_iloc

    def get_n_splits(self, y=None) -> int:
        """Return the number of splits.

        Delegates to ``cv.get_n_splits`` on the distinct instance keys of ``y``.

        Parameters
        ----------
        y : pd.Series, pd.DataFrame or pd.MultiIndex, default=None
            Panel or hierarchical data, or its index, used to derive the
            instance keys. Must be provided to determine the number of folds.

        Returns
        -------
        n_splits : int
            The number of splits.
        """
        if not isinstance(y, pd.Index):
            y = self._check_y(y, allow_index=True)[0]
            y = y.index
        inst_ix = y.droplevel(-1).unique()
        return self.cv.get_n_splits(inst_ix)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the splitter.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
            `create_test_instance` uses the first (or only) dictionary in `params`
        """
        from sklearn.model_selection import KFold, ShuffleSplit

        params1 = {"cv": KFold(n_splits=3)}
        params2 = {"cv": ShuffleSplit(n_splits=3)}
        return [params1, params2]
