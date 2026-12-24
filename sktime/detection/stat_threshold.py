# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
# Ported from skchange (BSD-3-Clause), original authors: Tveten
"""Anomaly detection by thresholding segment statistics."""

__author__ = ["Tveten"]
__all__ = ["StatThresholdAnomaliser"]

import numpy as np
import pandas as pd

from sktime.detection._formatters import changepoints_to_segments, format_segments
from sktime.detection.base import BaseDetector


class StatThresholdAnomaliser(BaseDetector):
    """Anomaly detection by thresholding segment statistics.

    Segments data using a change-point detector, computes a statistic per
    segment, and flags segments whose statistic falls outside a given range
    as anomalous.

    Parameters
    ----------
    change_detector : BaseDetector
        Change-point detector used to segment the data.
    stat : callable, default=np.mean
        Statistic applied per segment.  Must accept a 1-D array and return
        a scalar.
    stat_lower : float, default=-1.0
        Lower threshold — segments with ``stat < stat_lower`` are anomalous.
    stat_upper : float, default=1.0
        Upper threshold — segments with ``stat > stat_upper`` are anomalous.

    Examples
    --------
    >>> from sktime.detection.stat_threshold import StatThresholdAnomaliser
    >>> from sktime.detection.moving_window import MovingWindow
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(42)
    >>> X = pd.DataFrame(rng.standard_normal((100, 1)))
    >>> X.iloc[40:60] += 10.0
    >>> detector = StatThresholdAnomaliser(
    ...     change_detector=MovingWindow(bandwidth=5),
    ...     stat_lower=-2.0,
    ...     stat_upper=2.0,
    ... )
    >>> detector.fit_predict(X)  # doctest: +SKIP
    """

    _tags = {
        "capability:missing_values": False,
        "capability:multivariate": False,
        "fit_is_empty": True,
        "task": "segmentation",
        "learning_type": "unsupervised",
    }

    def __init__(
        self,
        change_detector,
        stat=np.mean,
        stat_lower=-1.0,
        stat_upper=1.0,
    ):
        self.change_detector = change_detector
        self.stat = stat
        self.stat_lower = stat_lower
        self.stat_upper = stat_upper
        super().__init__()

        if self.stat_lower > self.stat_upper:
            raise ValueError(
                f"stat_lower ({self.stat_lower}) must be less than or equal"
                f" to stat_upper ({self.stat_upper})."
            )

    def _fit(self, X, y=None):
        """No-op (stateless detector)."""
        return self

    def _predict(self, X):
        """Detect anomalous segments in *X*.

        Parameters
        ----------
        X : pd.DataFrame
            Time series data (univariate).

        Returns
        -------
        pd.DataFrame
            ``"ilocs"`` column with ``pd.Interval`` objects representing
            anomalous segments (left-closed).
        """
        if len(X) == 0:
            return format_segments(np.array([]), np.array([]))

        detector = self.change_detector.clone()
        detector.fit(X)
        pred = detector.predict(X)

        if detector.get_tag("task") == "segmentation":
            values = pred["ilocs"].to_numpy()
            if len(values) == 0:
                bounds = [(0, len(X))]
            elif isinstance(values[0], pd.Interval):
                raw = sorted(
                    ((int(s.left), int(s.right)) for s in values),
                    key=lambda seg: (seg[0], seg[1]),
                )
                bounds = []
                cursor = 0
                for start, end in raw:
                    start = max(0, min(start, len(X)))
                    end = max(0, min(end, len(X)))
                    if start > cursor:
                        bounds.append((cursor, start))
                    if end > start:
                        bounds.append((start, end))
                    cursor = max(cursor, end)
                if cursor < len(X):
                    bounds.append((cursor, len(X)))
            else:
                labels = values.astype(int)
                cps = np.flatnonzero(np.diff(labels)) + 1
                starts, ends = changepoints_to_segments(cps, len(X))
                bounds = [(int(s), int(e)) for s, e in zip(starts, ends)]
        else:
            changepoints = np.unique(pred["ilocs"].to_numpy(dtype=int))
            changepoints = changepoints[(changepoints > 0) & (changepoints < len(X))]
            starts, ends = changepoints_to_segments(changepoints, len(X))
            bounds = [(int(start), int(end)) for start, end in zip(starts, ends)]

        anomalies = []
        for start, end in bounds:
            segment_stat = self.stat(X.iloc[start:end, 0].to_numpy())
            if segment_stat < self.stat_lower or segment_stat > self.stat_upper:
                anomalies.append((start, end))

        if not anomalies:
            return format_segments(np.array([]), np.array([]))
        anom_starts = np.array([a[0] for a in anomalies])
        anom_ends = np.array([a[1] for a in anomalies])
        return format_segments(anom_starts, anom_ends)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        from sktime.detection.moving_window import MovingWindow

        params = [
            {
                "change_detector": MovingWindow(bandwidth=3),
                "stat": np.mean,
                "stat_lower": -1.0,
                "stat_upper": 1.0,
            },
            {
                "change_detector": MovingWindow(bandwidth=5),
                "stat": np.median,
                "stat_lower": -2.0,
                "stat_upper": 2.0,
            },
        ]
        return params
