"""Implements Chronos-3 forecaster."""

__all__ = ["Chronos3Forecaster"]

from sktime.forecasting.base import BaseForecaster


class Chronos3Forecaster(BaseForecaster):
    """Interface to the Chronos-3 Zero-Shot Forecaster by Amazon Research.

    Chronos-3 is a family of pretrained time series foundation models developed
    by Amazon for zero-shot forecasting, available in five sizes from
    ``amazon/chronos-3-tiny`` to ``amazon/chronos-3-large``. It supports
    univariate, multivariate, and covariate-informed forecasting, with a context
    length of up to 32,768 steps and 103 quantile levels from 0.001 to 0.999.
    The official code and announcement are given at [1]_ and [2]_.

    This estimator is an early skeleton. Model loading, ``fit``, ``predict`` and
    ``predict_proba`` are not implemented yet, and calling them raises
    ``NotImplementedError``. Text steering and aggregate (sum, max, min)
    forecasts of Chronos-3 are not planned for the first version.

    Parameters
    ----------
    model_path : str, default="amazon/chronos-3-base"
        Path to the Chronos-3 HuggingFace model.

    config : dict, optional, default=None
        Configuration overrides. The supported keys are not yet defined.

    seed : int or None, optional, default=None
        Random seed for reproducibility.

    ignore_deps : bool, optional, default=False
        If True, dependency checks are skipped.

    References
    ----------
    .. [1] https://github.com/amazon-science/chronos-forecasting
    .. [2] https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.chronos3 import Chronos3Forecaster
    >>> from sktime.split import temporal_train_test_split
    >>> y = load_airline()
    >>> y_train, y_test = temporal_train_test_split(y)
    >>> forecaster = Chronos3Forecaster("amazon/chronos-3-base")  # doctest: +SKIP
    >>> forecaster.fit(y_train)  # doctest: +SKIP
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    """

    _tags = {
        "category": ["deep_learning", "foundation_model"],
        "authors": ["hasanfaesal", "abdulfatir", "lostella"],
        "maintainers": ["hasanfaesal"],
        "python_dependencies": ["chronos-forecasting>=3.0.0,<4.0.0"],
        "capability:exogenous": True,
        "requires-fh-in-fit": False,
        "X-y-must-have-same-index": False,
        "capability:missing_values": False,
        "capability:pred_int": True,
        "capability:pred_int:insample": False,
        "y_inner_mtype": "pd.DataFrame",
        "X_inner_mtype": "pd.DataFrame",
        "capability:multivariate": True,
        "capability:insample": False,
        "capability:non_contiguous_X": False,
        "tests:vm": True,
        "tests:specific": ["sktime.forecasting.tests.test_chronos3"],
    }

    def __init__(
        self,
        model_path: str = "amazon/chronos-3-base",
        config: dict = None,
        seed: int | None = None,
        ignore_deps: bool = False,
    ):
        self.model_path = model_path
        self.seed = seed
        self.config = config
        self.ignore_deps = ignore_deps

        super().__init__()

    def __dynamic_tags__(self):
        """Dynamic tag setter logic for setting tag values conditional on parameters.

        This method should be used for setting dynamic tags only.
        """
        if self.ignore_deps:
            self.set_tags(python_dependencies=[])

    def _fit(self, y, X=None, fh=None):
        """Fit the forecaster to training data.

        Parameters
        ----------
        y : pd.DataFrame
            Target time series.
        X : pd.DataFrame, optional
            Exogenous covariates.
        fh : ForecastingHorizon, optional
            Forecasting horizon.

        Returns
        -------
        self
        """
        # TODO: load the pipeline via a cached ``Chronos3Pipeline``
        raise NotImplementedError("Chronos3Forecaster._fit is not implemented yet.")

    def _predict(self, fh, X=None):
        """Forecast time series at future horizon.

        Parameters
        ----------
        fh : ForecastingHorizon
            Forecasting horizon.
        X : pd.DataFrame, optional
            Future exogenous covariates.

        Returns
        -------
        y_pred : pd.DataFrame
            Point forecasts.
        """
        # TODO: median of the quantile forecast as the point forecast
        raise NotImplementedError("Chronos3Forecaster._predict is not implemented yet.")

    def _predict_proba(self, fh, X=None, marginal=True):
        """Compute/return fully probabilistic forecasts.

        Parameters
        ----------
        fh : ForecastingHorizon
            Forecasting horizon.
        X : pd.DataFrame, optional
            Future exogenous covariates.
        marginal : bool, optional (default=True)
            Whether the returned distribution is marginal by time index.

        Returns
        -------
        pred_dist : skpro BaseDistribution
            Predictive distribution.
        """
        # TODO: HistogramQPD on the native quantile grid
        raise NotImplementedError(
            "Chronos3Forecaster._predict_proba is not implemented yet."
        )

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return [
            {"model_path": "amazon/chronos-3-tiny"},
            {"model_path": "amazon/chronos-3-tiny", "seed": 42},
        ]
