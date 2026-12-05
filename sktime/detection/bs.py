"""Binary segmentation change point detector."""

from collections import deque

import numpy as np
import pandas as pd

from sktime.detection.base import BaseDetector

__author__ = ["Alex-JG3"]


class BinarySegmentation(BaseDetector):
    """Binary segmentation change point detector.

    This method finds change points by fitting piecewise constant functions to a
    timeseries. Change points are selected according to the CUMSUM statistic.

    Parameters
    ----------
    threshold : float
        Threshold for the CUMSUM statistic. Change points that do not increase the
        CUMSUM statistic above this threshold are ignored.
    min_cp_distance : int
        Minimum distance between change points.
    max_iter : int
        Maximum number of interactions before the found change points are returned.

    Notes
    -----
    This is based on the implementation of binary segmentation described in [1]_.

    References
    ----------
    .. [1] Fryzlewicz, Piotr. "WILD BINARY SEGMENTATION FOR MULTIPLE CHANGE-POINT
           DETECTION." The Annals of Statistics, vol. 42, no. 6, 2014, pp. 2243-81.
           JSTOR, http://www.jstor.org/stable/43556493. Accessed 4 July 2024.

    Examples
    --------
    >>> import pandas as pd
    >>> from sktime.detection.bs import BinarySegmentation
    >>> model = BinarySegmentation(threshold=1)
    >>> X = pd.Series([1, 1, 1, 1, 5, 5, 5, 5])
    >>> model.fit_predict(X)
       ilocs
    0      3
    >>> X = pd.Series([1.1, 1.3, -1.4, -1.4, 5.5, 5.6])
    >>> model.fit_predict(X)
       ilocs
    0      1
    1      3
    """

    _tags = {
        # packaging info
        # --------------
        "authors": "Alex-JG3",
        "maintainers": "Alex-JG3",
        # estimator type
        # --------------
        "fit_is_empty": True,
        "capability:multivariate": False,
        "task": "change_point_detection",
        "learning_type": "unsupervised",
        "X_inner_mtype": "pd.Series",
    }

    def __init__(self, threshold, min_cp_distance=0, max_iter=10000):
        self.threshold = threshold
        self.min_cp_distance = min_cp_distance
        self.max_iter = max_iter
        super().__init__()

    def _cumsum_statistic(self, X, start, end, change_point):
        """Calculate CUMSUM statistic to evaluate a change point.

        The CUMSUM statistic measures the quality of the fit on 'X' of a piecewise
        constant function that starts at 'start', ends at 'end', and has one change
        point at 'change_point'. This is taken from [1]_.

        Parameters
        ----------
        X : pd.Series
            Timeseries on which the cumsum statistic is calculated.
        start : int
            Index (in terms of 'iloc') of the start of the left segment.
        end : int
            Index (in terms of 'iloc') of the end of the right segment.
        change_point : int
            Index (in terms of 'iloc') of the change point in the piecewise constant
            function.

        Returns
        -------
        float
            The CUMSUM statistic which is a positive float. A larger value indicates a
            bigger difference between the left and right segments.
        """
        if change_point < start or change_point >= end:
            raise RuntimeError("The change point must be within 'start' and 'end'.")

        n = end - start + 1
        w_left = np.sqrt((end - change_point) / (n * (change_point - start + 1)))
        w_right = np.sqrt((change_point - start + 1) / (n * (end - change_point)))

        left = X.iloc[start : change_point + 1].to_numpy()
        right = X.iloc[change_point + 1 : end + 1].to_numpy()
        cumsum_statistic = w_left * np.sum(left) - w_right * np.sum(right)

        return np.abs(cumsum_statistic)

    def _find_change_points(self, X, threshold, min_cp_distance=0, max_iter=10000):
        """Find change points in 'X' between the 'start' and 'end' index.

        Parameters
        ----------
        X : pd.Series
            Timeseries data on which the change points will be found.
        threshold : float
            Threshold for a change point to be kept.
        min_cp_distance : int
            Minimum distance between change points.
        max_iter : int
            Maximum number of interactions before the found change points are returned.

        Returns
        -------
        list[int]
            A list of the found change points.
        """
        change_points = []
        raw = X.to_numpy(copy=False) if hasattr(X, "to_numpy") else np.asarray(X)
        # Keep signed-integer input in int64 so the sums stay exact: converting
        # to float64 loses integer change points above 2**53. Only non-integer
        # input takes the float64 path.
        is_integer = np.issubdtype(raw.dtype, np.signedinteger)
        values = (
            raw.astype(np.int64, copy=False)
            if is_integer
            else raw.astype(np.float64, copy=False)
        )

        # List for storing the start and end indexes of the segments in which change
        # points are searched
        segment_indexes = deque([(0, len(values) - 1)])

        i = 0
        while i < max_iter:
            i += 1
            if len(segment_indexes) == 0:
                return change_points

            start, end = segment_indexes.popleft()

            # Skip change points at the start and end of the segment to avoid segments
            # that are too small
            cp_start = start + min_cp_distance
            cp_end = end - min_cp_distance

            if cp_end <= cp_start:
                continue

            if cp_start < start or cp_end > end:
                raise RuntimeError("The change point must be within 'start' and 'end'.")

            seg = values[start : end + 1]
            n = end - start + 1
            k_start = cp_start - start
            k_end = cp_end - start

            # Compute left and right segment sums independently per segment to avoid
            # cross-segment floating-point cancellation from a global prefix sum.
            if is_integer:
                left_sums = np.cumsum(seg[:k_end], dtype=np.int64)[k_start:]
                right_sums = np.cumsum(seg[k_start + 1 :][::-1], dtype=np.int64)[
                    ::-1
                ][: k_end - k_start]
            else:
                # Center the segment on its median before accumulating: a large
                # constant offset would otherwise inflate the costs through
                # floating-point drift in the cumulative sums. Centering is neutral
                # for the statistic, since w_left * left_len == w_right * right_len.
                # The median (not the mean or the first value) keeps a large early
                # spike from contaminating the centered values.
                center = np.median(seg)
                seg = seg - center
                left_sums = np.cumsum(seg[:k_end])[k_start:]
                right_sums = np.cumsum(seg[k_start + 1 :][::-1])[::-1][
                    : k_end - k_start
                ]

            left_len = np.arange(k_start + 1, k_end + 1, dtype=np.float64)
            right_len = n - left_len
            w_left = np.sqrt(right_len / (n * left_len))
            w_right = np.sqrt(left_len / (n * right_len))
            costs = np.abs(w_left * left_sums - w_right * right_sums)

            best_idx = int(np.argmax(costs))
            if costs[best_idx] > threshold:
                new_change_point = cp_start + best_idx
                change_points.append(new_change_point)
                segment_indexes.append((start, new_change_point))
                segment_indexes.append((new_change_point + 1, end))

        return change_points

    def _predict(self, X, Y=None):
        """Find the change points on 'X'.

        Parameters
        ----------
        X : pd.Series
            Timeseries on which the change points will be detected.
        Y : any
            Unused argument. Included for compatibility with sklearn.

        Returns
        -------
        pd.Series
            Series whose values are the indexes of the change points.
        """
        change_points = self._find_change_points(
            X, self.threshold, self.min_cp_distance, self.max_iter
        )
        change_points.sort()
        return pd.Series(change_points, dtype="int64")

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
        params0 = {"threshold": 1}
        params1 = {"threshold": 0.1, "min_cp_distance": 1, "max_iter": 100}
        return [params0, params1]
