# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Numerically stable interval sums of squared deviations."""

import numpy as np

from sktime.detection._utils import col_cumsum


def interval_squared_deviations(X, starts, ends, mean=None):
    """Calculate interval squared deviations with a cancellation fallback."""
    X = np.asarray(X, dtype=np.float64)
    n = (ends - starts).reshape(-1, 1)

    if mean is None:
        centered = X - X.mean(axis=0)
        sums = col_cumsum(centered, init_zero=True)
        sums2 = col_cumsum(centered**2, init_zero=True)

        partial_sums = sums[ends] - sums[starts]
        partial_sums2 = sums2[ends] - sums2[starts]
        correction = partial_sums**2 / n

        result = partial_sums2 - correction
        scale = sums2[ends] + sums2[starts] + correction
    else:
        residuals = X - mean
        sums2 = col_cumsum(residuals**2, init_zero=True)

        result = sums2[ends] - sums2[starts]
        scale = sums2[ends] + sums2[starts]

    # Recompute intervals where cancellation may affect accuracy.
    tolerance = np.sqrt(np.finfo(np.float64).eps)
    unstable = (
        ~np.isfinite(result)
        | ~np.isfinite(scale)
        | ((scale > 0) & (result <= tolerance * scale))
    )

    for i in np.flatnonzero(np.any(unstable, axis=1)):
        segment = X[starts[i] : ends[i]]

        if mean is None:
            segment = segment - segment[0]
            residuals = segment - segment.mean(axis=0)
        else:
            residuals = segment - mean

        result[i] = np.sum(residuals**2, axis=0)

    return result
