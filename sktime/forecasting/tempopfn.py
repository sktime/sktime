# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

"""Implements TempoPFN forecaster."""

__all__ = ["TempoPFNForecaster"]

from sktime.forecasting.base import BaseForecaster


class TempoPFNForecaster(BaseForecaster):
    """Interface to the TempoPFN zero-shot forecaster.

    TempoPFN is a univariate time series foundation model based on a linear
    RNN, pretrained entirely on synthetic data. It returns nine quantiles,
    from 0.1 to 0.9, and handles missing values with a learned NaN embedding.
    The official paper, code, and weights are given at [1]_, [2]_, and [3]_.

    This estimator is an early skeleton. Model loading, ``fit``, ``predict``
    and ``predict_proba`` are not implemented yet, and calling them raises
    ``NotImplementedError``.

    Parameters
    ----------
    model_path : str, default="AutoML-org/TempoPFN"
        Hugging Face repository id or local path of the TempoPFN checkpoint.

    device : str or None, optional, default=None
        PyTorch device string, e.g. ``"cuda"`` or ``"cpu"``.
        If ``None``, the device is chosen later by the implementation.

    seed : int or None, optional, default=None
        Random seed for reproducibility.

    References
    ----------
    .. [1] https://arxiv.org/abs/2510.25502
    .. [2] https://github.com/automl/TempoPFN
    .. [3] https://huggingface.co/AutoML-org/TempoPFN

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.tempopfn import TempoPFNForecaster
    >>> from sktime.split import temporal_train_test_split
    >>> y = load_airline()
    >>> y_train, y_test = temporal_train_test_split(y)
    >>> forecaster = TempoPFNForecaster()  # doctest: +SKIP
    >>> forecaster.fit(y_train)  # doctest: +SKIP
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    """

    _tags = {
        "category": ["deep_learning", "foundation_model"],
        "authors": ["vlad-moroshan", "arberzela", "hasanfaesal"],
        "maintainers": ["hasanfaesal"],
        "capability:multivariate": False,
        "capability:exogenous": False,
        "capability:missing_values": True,
        "capability:pred_int": True,
        "capability:pred_int:insample": False,
        "capability:insample": False,
        "requires-fh-in-fit": False,
        "y_inner_mtype": "pd.DataFrame",
        "tests:vm": True,
        "tests:specific": ["sktime.forecasting.tests.test_tempopfn"],
    }

    def __init__(
        self,
        model_path: str = "AutoML-org/TempoPFN",
        device: str | None = None,
        seed: int | None = None,
    ):
        self.model_path = model_path
        self.device = device
        self.seed = seed

        super().__init__()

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
        # TODO: load the checkpoint from AutoML-org/TempoPFN with _multiton caching
        raise NotImplementedError("TempoPFNForecaster._fit is not implemented yet.")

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
        # TODO: median of the nine quantiles as the point forecast
        raise NotImplementedError("TempoPFNForecaster._predict is not implemented yet.")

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
        # TODO: HistogramQPD on the native quantile grid from 0.1 to 0.9
        raise NotImplementedError(
            "TempoPFNForecaster._predict_proba is not implemented yet."
        )

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return [
            {"model_path": "AutoML-org/TempoPFN"},
            {"model_path": "AutoML-org/TempoPFN", "seed": 42},
        ]
