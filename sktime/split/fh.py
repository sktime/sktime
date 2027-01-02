#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Forecasting horizon based train test split utility function."""

import numpy as np
import pandas as pd

from sktime.split.base import BaseSplitter
from sktime.utils.validation.forecasting import check_fh


class ForecastingHorizonSplitter(BaseSplitter):
    r"""Splitter that creates a single train/test split based on a forecasting horizon.

    Let :math:`t_0, \ldots, t_{n-1}` be the index of a single series and
    :math:`H` the forecasting horizon. The splitter yields exactly one pair
    of training and test folds.

    For a relative horizon, offsets count observations, even on an irregular
    index. The cutoff position is :math:`c = n - 1 - \max H`. The following
    rules assume that the cutoff and every test position are within the
    series, i.e., :math:`0 \leq c < n` and :math:`0 \leq c + h < n` for
    every :math:`h \in H`. The largest offset selects the last observation.

    * The training fold contains positions :math:`0, \ldots, c`, inclusive.
    * The test fold contains positions :math:`c + h` for :math:`h \in H`.
      Gaps in the horizon can leave observations out of both folds.
      An offset of zero selects the cutoff itself. Negative offsets select
      earlier training observations. Use only positive offsets for a
      strictly out-of-sample test fold.

    For an absolute horizon, the training fold contains all observations
    with :math:`t_i < \min H`. The test fold contains only observations
    whose labels :math:`t_i` occur in :math:`H`.

    Parameters
    ----------
    fh : ForecastingHorizon or compatible input
        Relative integer offsets or absolute index labels for the test fold.
        A positive integer ``k`` specifies offsets 1 through ``k``. To use
        integers as absolute labels, pass a ``ForecastingHorizon`` with
        ``is_relative=False``.

    Examples
    --------
    >>> import pandas as pd
    >>> from sktime.forecasting.base import ForecastingHorizon
    >>> from sktime.split import ForecastingHorizonSplitter
    >>> y = pd.Series(range(8))
    >>> splitter = ForecastingHorizonSplitter(fh=2)
    >>> train, test = next(splitter.split(y))
    >>> train.tolist()
    [0, 1, 2, 3, 4, 5]
    >>> test.tolist()
    [6, 7]

    Negative and zero offsets can put training observations in the test fold.
    Here the cutoff is at position 5.

    >>> splitter = ForecastingHorizonSplitter(fh=[-1, 0, 2])
    >>> train, test = next(splitter.split(y))
    >>> train.tolist(), test.tolist()
    ([0, 1, 2, 3, 4, 5], [4, 5, 7])

    For an irregular index, relative offsets still count observations.
    Use ``split_loc`` to see the corresponding index labels.

    >>> y = pd.Index([1, 3, 7, 8, 10, 31, 32, 40, 60, 110])
    >>> splitter = ForecastingHorizonSplitter(fh=[2, 5])
    >>> train, test = next(splitter.split_loc(y))
    >>> train.tolist(), test.tolist()
    ([1, 3, 7, 8, 10], [32, 110])

    The same two test labels give a longer training fold when specified
    as an absolute horizon. It includes every label before 32.

    >>> fh = ForecastingHorizon([32, 110], is_relative=False)
    >>> train, test = next(ForecastingHorizonSplitter(fh).split_loc(y))
    >>> train.tolist(), test.tolist()
    ([1, 3, 7, 8, 10, 31], [32, 110])
    """

    _tags = {
        "split_hierarchical": False,
    }

    def __init__(self, fh):
        self.fh = fh
        super().__init__()

    def _split(self, y: pd.Index):
        """Return train/test indices based on forecasting horizon."""
        fh = check_fh(self.fh, freq=y)
        idx = fh.to_pandas()

        if fh.is_relative:
            min_step, max_step = idx.min(), idx.max()
            steps = np.asarray(idx) - min_step

            n_train = len(y) - max_step
            first_test_ix = n_train - 1 + min_step

            train_ix = np.arange(n_train)
            test_ix = (np.arange(first_test_ix, len(y)))[steps]

        else:
            min_step, max_step = idx.min(), idx.max()

            train_ix = np.where(y < min_step)[0]
            test_ix = y.get_indexer(idx)

        yield train_ix, test_ix

    def get_n_splits(self, y: pd.Index | None = None) -> int:
        """Return number of splits (always 1)."""
        return 1

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the splitter."""
        from sktime.forecasting.base import ForecastingHorizon

        fh_rel = ForecastingHorizon([1, 2, 3], is_relative=True)
        fh_abs = ForecastingHorizon([7, 8, 9], is_relative=True)
        fh_abs_2 = ForecastingHorizon([-2, 5], is_relative=True)

        # absolute horizons are tested indirectly through
        # testing temporal_train_test_split
        # it is not possible via get_test_params, since
        # the fh type must depend on the data index type

        return [{"fh": fh_rel}, {"fh": fh_abs}, {"fh": fh_abs_2}]
