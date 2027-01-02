"""MultiRocket transform."""

import multiprocessing

import numpy as np
import pandas as pd

from sktime.transformations.base import BaseTransformer
from sktime.utils.warnings import warn

__author__ = ["ChangWeiTan", "fstinner", "angus924"]


class MultiRocket(BaseTransformer):
    """Multi RandOm Convolutional KErnel Transform (MultiRocket).

    MultiRocket [1]_ is uses the same set of kernels as MiniRocket on both the raw
    series and the first order differenced series representation. It uses a different
    set of dilations and used for each representation. In addition to percentage of
    positive values (PPV) MultiRocket adds 3 pooling operators: Mean of Positive
    Values (MPV); Mean of Indices of Positive Values (MIPV); and Longest Stretch of
    Positive Values (LSPV). This version is for univariate time series only. Use class
    MultiRocketMultivariate for multivariate input.

    This transformer fits one set of paramereters per individual series,
    and applies the transform with fitted parameter i to the i-th series in transform.
    Vanilla use requires same number of series in fit and transform.

    To fit and transform series at the same time,
    without an identification of fit/transform instances,
    wrap this transformer in ``FitInTransform``,
    from ``sktime.transformations.compose``.

    Parameters
    ----------
    num_kernels : int, default = 6,250
       number of random convolutional kernels. This should be a multiple of 84.
       If it is lower than 84, it will be set to 84. If it is higher than 84
       and not a multiple of 84, the number of kernels used to transform the
       data will rounded down to the next positive multiple of 84.
    max_dilations_per_kernel : int, default = 32
        maximum number of dilations per kernel.
    normalise : bool, default False
    n_jobs : int, default=1
        The number of jobs to run in parallel for `transform`. ``-1`` means using all
        processors.
    random_state : None or int, default = None
    original_implementation : bool, default=False
        whether to reproduce the original reference implementation by the
        authors, rather than the algorithm as specified in [1]_.
        If False (default), the corrected transform is used.
        If True, the transform reproduces the reference implementation
        of [2]_, which deviates from the specification in [1]_; this is
        retained for reproducibility of published results, and for users
        with downstream models fitted on features produced by it.
        See the notes on the differences below.
    n_features_per_kernel : int, default="deprecated"
        Deprecated, and will be removed in sktime 1.4.0. MultiRocket always
        computes 4 features per kernel, so any value passed is ignored.

    Attributes
    ----------
    parameter : tuple
        parameter (dilations, num_features_per_dilation, biases) for
        transformation of input X
    parameter1 : tuple
        parameter (dilations, num_features_per_dilation, biases) for
        transformation of input X1 = np.diff(X, 1)
    num_kernels_ : int
        The true number of kernels used in the rocket transform. This is
        num_kernels rounded down to the nearest multiple of 84. It is 84 if
        num_kernels is less than 84. The calculated number of features is given
        as 8*num_kernels_.

    See Also
    --------
    MultiRocketMultivariate, MiniRocket, MiniRocketMultivariate, Rocket

    References
    ----------
    .. [1] Tan, Chang Wei and Dempster, Angus and Bergmeir, Christoph and
    Webb, Geoffrey I, "MultiRocket: Multiple pooling operators and transformations
    for fast and effective time series classification",2022,
    https://link.springer.com/article/10.1007/s10618-022-00844-1
    https://arxiv.org/abs/2102.00457

    .. [2] Tan, Chang Wei, "MultiRocket reference implementation",
    https://github.com/ChangWeiTan/MultiRocket

    Notes
    -----
    The transform implemented here follows the algorithm as specified in [1]_,
    and is not identical to the reference implementation [2]_ by the same
    authors, which deviates from the specification. Set
    ``original_implementation=True`` to reproduce [2]_ exactly.

    The differences, all confined to the pass over the first order difference:

    * the convolution windows are sized from the undifferenced series length,
      while [1]_ specifies that "the length, weights and padding are the same
      for both base and first order difference time series".

    Examples
    --------
     >>> from sktime.transformations.rocket import Rocket
     >>> from sktime.datasets import load_unit_test
     >>> X_train, y_train = load_unit_test(split="train") # doctest: +SKIP
     >>> X_test, y_test = load_unit_test(split="test") # doctest: +SKIP
     >>> trf = MultiRocket(num_kernels=512) # doctest: +SKIP
     >>> trf.fit(X_train) # doctest: +SKIP
     MultiRocket(...)
     >>> X_train = trf.transform(X_train) # doctest: +SKIP
     >>> X_test = trf.transform(X_test) # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["ChangWeiTan", "fstinner", "angus924"],
        "maintainers": ["ChangWeiTan", "fstinner", "angus924"],
        "python_dependencies": "numba",
        # estimator type
        # --------------
        "capability:multivariate": False,
        "fit_is_empty": False,
        "scitype:transform-input": "Series",
        # what is the scitype of X: Series, or Panel
        "scitype:transform-output": "Primitives",
        # what is the scitype of y: None (not needed), Primitives, Series, Panel
        "scitype:instancewise": False,  # is this an instance-wise transform?
        "X_inner_mtype": "numpy3D",  # which mtypes do _fit/_predict support for X?
        "y_inner_mtype": "None",  # which mtypes do _fit/_predict support for X?
        "capability:random_state": True,
        "property:randomness": "derandomized",
    }

    def __init__(
        self,
        num_kernels=6_250,
        max_dilations_per_kernel=32,
        normalise=False,
        n_jobs=1,
        random_state=None,
        original_implementation=False,
        n_features_per_kernel="deprecated",
    ):
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.n_features_per_kernel = n_features_per_kernel
        self.num_kernels = num_kernels
        self.num_kernels_ = None
        self.normalise = normalise
        self.n_jobs = n_jobs
        self.original_implementation = original_implementation
        self.random_state = random_state if isinstance(random_state, int) else None

        self.parameter = None
        self.parameter1 = None

        super().__init__()

    def __post_init__(self):
        """Post-init constructor logic, can be used by inheriting classes.

        This method should be used for:

        * parameter validation
        * initialization logic beyond self.param = param
        * any soft dependency imports in the constructor
        """
        _check_n_features_per_kernel(self)

    def _fit(self, X, y=None):
        """Fit dilations and biases to input time series.

        Parameters
        ----------
        X : 3D np.ndarray of shape = [n_instances, n_dimensions, series_length]
            panel of time series to transform
        y : ignored argument for interface compatibility

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64)
        if not X.flags.writeable:
            X = X.copy()
        X = X.reshape(X.shape[0], X.shape[1] * X.shape[2])
        if self.normalise:
            X = (X - X.mean(axis=-1, keepdims=True)) / (
                X.std(axis=-1, keepdims=True) + 1e-8
            )

        self.parameter = self._get_parameter(X)

        _X1 = np.diff(X, 1)
        self.parameter1 = self._get_parameter(_X1)
        if self.num_kernels < 84:
            self.num_kernels_ = 84
        else:
            self.num_kernels_ = (self.num_kernels // 84) * 84

        return self

    def _transform(self, X, y=None):
        """Transform input time series using random convolutional kernels.

        Parameters
        ----------
        X : 3D np.ndarray of shape = [n_instances, n_dimensions, series_length]
            panel of time series to transform
        y : ignored argument for interface compatibility

        Returns
        -------
        pandas DataFrame, transformed features
        """
        from numba import get_num_threads, set_num_threads

        from sktime.transformations.rocket._multirocket_numba import (
            _nan_to_num_inplace,
            _transform,
        )

        X = np.asarray(X, dtype=np.float64)
        if not X.flags.writeable:
            X = X.copy()
        X = X.reshape(X.shape[0], X.shape[1] * X.shape[2])
        if self.normalise:
            X = (X - X.mean(axis=-1, keepdims=True)) / (
                X.std(axis=-1, keepdims=True) + 1e-8
            )

        X1 = np.diff(X, 1)

        # change n_jobs depended on value and existing cores
        prev_threads = get_num_threads()
        if self.n_jobs < 1 or self.n_jobs > multiprocessing.cpu_count():
            n_jobs = multiprocessing.cpu_count()
        else:
            n_jobs = self.n_jobs
        set_num_threads(n_jobs)

        X = _transform(
            X,
            X1,
            self.parameter,
            self.parameter1,
            self.original_implementation,
        )
        _nan_to_num_inplace(X)

        set_num_threads(prev_threads)
        # # from_2d_array_to_3d_numpy
        # _X = np.reshape(_X, (_X.shape[0], 1, _X.shape[1])).astype(np.float64)
        return pd.DataFrame(X)

    def _get_parameter(self, X):
        from sktime.transformations.rocket._multirocket_numba import (
            _fit_biases,
            _fit_dilations,
            _quantiles,
        )

        _, input_length = X.shape

        num_kernels = 84

        dilations, num_features_per_dilation = _fit_dilations(
            input_length, self.num_kernels, self.max_dilations_per_kernel
        )

        num_features_per_kernel = np.sum(num_features_per_dilation)

        quantiles = _quantiles(num_kernels * num_features_per_kernel)

        biases = _fit_biases(
            X, dilations, num_features_per_dilation, quantiles, self.random_state
        )

        return dilations, num_features_per_dilation, biases

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter sets for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
        Name of the set of test parameters to return, for use in tests. If no
        special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        params : dict or list of dict, default={}
        Parameters to create testing instances of the class.
        Each dict are parameters to construct an "interesting" test instance, i.e.,
        `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
        `create_test_instance` uses the first (or only) dictionary in `params`.
        """
        params1 = [
            {
                "num_kernels": 42,
                "max_dilations_per_kernel": 32,
                "normalise": False,
                "n_jobs": 1,
                "random_state": None,
            },
            {
                "num_kernels": 84,
                "max_dilations_per_kernel": 16,
                "normalise": True,
                "n_jobs": 1,
                "random_state": None,
                "original_implementation": True,
            },
        ]

        return params1


# todo 1.4.0: remove this function and its calls in MultiRocket,
# MultiRocketMultivariate, RocketClassifier, RocketRegressor and Arsenal, and
# remove the n_features_per_kernel parameter from their signatures and docstrings
def _check_n_features_per_kernel(obj):
    """Warn if the deprecated n_features_per_kernel parameter of obj is set.

    To be called from obj's post-init hook, e.g. _post_init or _get_delegate.
    """
    if obj.n_features_per_kernel == "deprecated":
        return

    warn(
        f"Parameter n_features_per_kernel of {type(obj).__name__} is deprecated "
        "and will be removed in sktime 1.4.0. MultiRocket always computes 4 "
        "features per kernel, so the value passed is ignored. Prior behaviour "
        "cannot be retained and no code change is needed to keep current "
        "results: remove the parameter from the call.",
        DeprecationWarning,
    )
