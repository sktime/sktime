"""Piecewise Aggregate Approximation Transformer."""

__author__ = ["steenrotsman"]

import numpy as np

from sktime.transformations.base import BaseTransformer


class PAA(BaseTransformer):
    """Piecewise Aggregate Approximation Transformer (PAA).

    PAA [1]_ is a dimensionality reduction technique that divides a time series
    into frames and takes their mean. This implementation offers two variants:
     1) the original, which takes the desired number of frames and can set the
     frame size to a fraction to support cases where the time series cannot be
     divided into the frames equally.
     2) a variant that takes the desired frame size and can decrease the frame
     size of the last frame to support cases where the time series is not
     evenly divisible into frames.

    Parameters
    ----------
    frames : int, optional (default=8, greater equal 1 if frame_size=0)
        length of transformed time series. Ignored if ``frame_size`` is set.
    frame_size : int, optional (default=0, greater equal 0)
        length of the frames over which the mean is taken. Overrides ``frames`` if > 0.

    References
    ----------
    .. [1] Keogh, E., Chakrabarti, K., Pazzani, M., and Mehrotra, S.
        Dimensionality Reduction for Fast Similarity Search
        in Large Time Series Databases.
        Knowledge and Information Systems 3, 263-286 (2001).
        https://doi.org/10.1007/PL00011669

    Examples
    --------
    >>> from numpy import arange
    >>> from sktime.transformations.paa import PAA

    >>> X = arange(10)
    >>> paa = PAA(frames=3)
    >>> paa.fit_transform(X)  # doctest: +SKIP
    array([1.2, 4.5, 7.8])
    >>> paa = PAA(frame_size=3)  # doctest: +SKIP
    array([1, 4, 7, 9])
    """

    _tags = {
        "authors": ["steenrotsman"],
        "maintainers": ["steenrotsman"],
        "scitype:transform-input": "Series",
        "scitype:transform-output": "Series",
        "scitype:instancewise": True,
        "scitype:transform-labels": "None",
        "X_inner_mtype": "np.ndarray",
        "y_inner_mtype": "None",
        "capability:multivariate": False,
        "requires_y": False,
        "fit_is_empty": True,
        "capability:inverse_transform": False,
        "capability:missing_values": False,
    }

    def __init__(self, frames=8, frame_size=0):
        self.frames = frames
        self.frame_size = frame_size

        super().__init__()

        self._check_params()

    def _transform(self, X, y=None):
        """Transform X and return a transformed version.

        private _transform containing core logic, called from transform

        Parameters
        ----------
        X : Series of mtype np.ndarray
            data to be transformed
        y : None
            unused

        Returns
        -------
        X_transformed : Series of mtype np.ndarray
            transformed version of X
        """
        if self.frame_size:
            return self._transform_frame_size(X)
        return self._transform_frames(X)

    def _transform_frames(self, X):
        """Original PAA definition.

        First performs validity check and handles trivial cases. If self.frames evenly
        divides X, calculation is easy. Else, values in X are weighed into the frames.
        """
        n = X.shape[0]
        frames = self.frames
        if frames > n:
            raise ValueError(
                "Series length cannot be shorter than the desired number of frames."
            )
        if not n % frames:
            return X.reshape(frames, -1).mean(axis=1).T

        # Measure boundaries in units of 1 / frames to get exact overlap weights.
        starts, offsets = np.divmod(np.arange(frames, dtype=np.int64) * n, frames)
        split_frames = np.flatnonzero(offsets)
        split_samples = starts[split_frames]

        # Sum whole observations locally, then add the split observations to
        # both adjacent frames.
        dtype = X.dtype
        is_timedelta = dtype.kind == "m"
        missing_frames = None
        if is_timedelta:
            # Work in integer ticks so a subtotal cannot become NaT.
            missing = np.isnat(X)
            X = X.astype(np.int64)
            if missing.any():
                missing_frames = np.logical_or.reduceat(missing, starts, axis=0)
                missing_frames[split_frames - 1] |= missing[split_samples]
                X[missing] = 0

        if X.dtype.kind in "biu":
            if not is_timedelta:
                dtype = np.float64
            # Each frame has total weight n, so n times the largest absolute
            # observation bounds every partial sum. Use Python integers when
            # that bound does not fit in int64.
            max_abs = max(abs(int(X.min())), abs(int(X.max())))
            accumulator = np.int64 if max_abs <= np.iinfo(np.int64).max // n else object
        else:
            accumulator = np.result_type(dtype, np.float64)
            if dtype.kind == "c":
                limit = np.finfo(accumulator).max / (2 * n)
                if limit < np.finfo(dtype).max and (
                    (np.abs(X.real) > limit).any() or (np.abs(X.imag) > limit).any()
                ):
                    # Reuse real-valued scaling and clipping independently so a
                    # large component cannot round away a tiny companion.
                    real = self._transform_frames(X.real)
                    imag = self._transform_frames(X.imag)
                    result = np.empty(real.shape, dtype=dtype)
                    result.real = real
                    result.imag = imag
                    return result
        whole = X.astype(accumulator, copy=True)
        split_values = whole[split_samples]
        whole[split_samples] = 0
        left_weights = offsets[split_frames].reshape((-1,) + (1,) * (X.ndim - 1))
        right_weights = frames - left_weights
        whole_weight = frames
        divisor = n
        scaled = None

        if X.dtype.kind == "f":
            max_value = np.finfo(accumulator).max
            limit = max_value / (2 * n)
            large_whole = np.abs(whole) > limit
            large_split = np.abs(split_values) > limit
            if large_whole.any() or large_split.any():
                scaled = np.logical_or.reduceat(large_whole, starts, axis=0)
                scaled[split_frames - 1] |= large_split
                scaled[split_frames] |= large_split

                # Use half-normalized weights for large frames, leaving headroom
                # for rounding. Keep the original weights for small frames to
                # avoid prematurely rounding their subnormal contributions.
                scale = np.where(scaled, accumulator.type(0.5) / n, 1)
                per_sample = np.where(scaled, frames * scale, 1)
                whole *= np.repeat(per_sample, np.diff(starts, append=n), axis=0)
                whole_weight = np.where(scaled, 1, frames)
                left_weights = left_weights * scale[split_frames - 1]
                right_weights = right_weights * scale[split_frames]
                divisor = np.where(scaled, 0.5, n)

        totals = np.add.reduceat(whole, starts, axis=0) * whole_weight
        totals[split_frames - 1] += split_values * left_weights
        totals[split_frames] += split_values * right_weights
        if is_timedelta:
            # Timedelta division truncates toward zero, unlike floor division.
            ticks = totals // n + ((totals < 0) & (totals % n != 0))
            result = ticks.astype(dtype)
            if missing_frames is not None:
                result[missing_frames] = np.array("NaT", dtype=dtype)
            return result
        if scaled is not None:
            # An average of finite observations cannot exceed their dtype limit.
            finite_scaled = scaled & np.isfinite(totals)
            half_max = max_value / 2
            totals[finite_scaled] = totals[finite_scaled].clip(-half_max, half_max)
        return (totals / divisor).astype(dtype, copy=False)

    def _transform_frame_size(self, X):
        if self.frame_size > X.shape[0]:
            raise ValueError(
                "Series length cannot be shorter than the desired frame size."
            )
        elif last_frame_length := (X.shape[0] % self.frame_size):
            last_frame_mean = np.mean(X[-last_frame_length:])
            last_frame_fill = [last_frame_mean] * (self.frame_size - last_frame_length)
            X = np.append(X, last_frame_fill)

        return np.mean(X.reshape(-1, self.frame_size), axis=1).T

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
        params1 = {"frames": 4}
        params2 = {"frame_size": 2}
        params3 = {"frame_size": 4}

        return [params1, params2, params3]

    def _check_params(self):
        for attribute in ["frames", "frame_size"]:
            if not isinstance(getattr(self, attribute), int):
                t = type(getattr(self, attribute)).__name__
                raise TypeError(f"{attribute} must be of type int. Found {t}.")

        if self.frames < 1 and not self.frame_size:
            raise ValueError("frames must be at least 1.")
