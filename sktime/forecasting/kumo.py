# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

"""Implements NVIDIA Kumo Forecast forecaster."""

__all__ = ["KumoForecaster"]

from sktime.forecasting.base import BaseForecaster


class KumoForecaster(BaseForecaster):
    """Interface to NVIDIA Kumo Forecast zero-shot forecaster.

    Kumo Forecast (formerly NV-Tesseract Forecasting) is an Apache-2.0
    pretrained time series forecasting model developed by NVIDIA. It pairs a
    MOMENT-1-large Transformer encoder (~340M parameters) with a pretrained
    forecasting head and optional cross-channel attention for multivariate
    series, supporting autoregressive rollout beyond its native 72-step
    horizon. The official code, announcement, and weights are given at [1]_,
    [2]_, and [3]_.

    This estimator is an early skeleton. Model loading, ``fit``, and
    ``predict`` are not implemented yet, and calling them raises
    ``NotImplementedError``.

    Parameters
    ----------
    model_path : str, default="nvidia/Kumo-Forecast"
        Hugging Face repository id or local directory containing model weights
        and standardizer artifacts.
    ckpt : str, default="run8_best_model_cr.pt"
        Checkpoint filename or path to load (e.g. ``"run8_best_model_cr.pt"``
        for cross-channel attention or ``"moment_head_512_6hr.pt"`` for the
        channel-independent head).
    use_cross_channel : bool, default=True
        Whether to enable cross-channel attention when using published
        checkpoints.
    seq_len : int, default=512
        Input context window length.
    model_horizon : int, default=72
        Native forecast horizon of the checkpoint. Longer horizons use
        autoregressive rollout.
    device : str or None, default=None
        PyTorch device string, e.g. ``"cpu"``, ``"cuda"``, or ``"mps"``.
        If ``None``, defaults to ``"cpu"``.
    revision : str or None, default=None
        Hugging Face Hub branch, tag, or commit SHA to pin the checkpoint.
    local_files_only : bool, default=False
        Whether to read only from the local Hugging Face cache without network
        access.

    References
    ----------
    .. [1] https://github.com/NVIDIA/Kumo-TS
    .. [2] https://huggingface.co/blog/nvidia/kumo-forecast
    .. [3] https://huggingface.co/nvidia/Kumo-Forecast

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.kumo import KumoForecaster
    >>> from sktime.split import temporal_train_test_split
    >>> y = load_airline()
    >>> y_train, y_test = temporal_train_test_split(y)
    >>> forecaster = KumoForecaster()  # doctest: +SKIP
    >>> forecaster.fit(y_train)  # doctest: +SKIP
    >>> y_pred = forecaster.predict(fh=3)  # doctest: +SKIP
    """

    _tags = {
        "category": ["deep_learning", "foundation_model"],
        "authors": ["agautam478", "neptunel", "manikandan-ravikiran", "hasanfaesal"],
        "maintainers": ["hasanfaesal"],
        "python_dependencies": [
            "torch>=2.4.0",
            "transformers>=4.36.0",
            "huggingface_hub>=0.22.0",
        ],
        "capability:multivariate": True,
        "y_inner_mtype": "pd.DataFrame",
        "capability:exogenous": False,
        "requires-fh-in-fit": False,
        "capability:missing_values": False,
        "capability:insample": False,
        "capability:pred_int": False,
        "capability:pred_int:insample": False,
        "tests:vm": True,
        "tests:libs": ["sktime.libs.kumo_forecast"],
        "tests:specific": ["sktime.forecasting.tests.test_kumo"],
    }

    def __init__(
        self,
        model_path: str = "nvidia/Kumo-Forecast",
        ckpt: str = "run8_best_model_cr.pt",
        use_cross_channel: bool = True,
        seq_len: int = 512,
        model_horizon: int = 72,
        device: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
    ):
        self.model_path = model_path
        self.ckpt = ckpt
        self.use_cross_channel = use_cross_channel
        self.seq_len = seq_len
        self.model_horizon = model_horizon
        self.device = device
        self.revision = revision
        self.local_files_only = local_files_only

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
        # TODO: load cached Kumo Forecast backbone and checkpoint
        raise NotImplementedError("KumoForecaster._fit is not implemented yet.")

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
        # TODO: run direct or autoregressive inference
        raise NotImplementedError("KumoForecaster._predict is not implemented yet.")

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return [
            {"model_path": "nvidia/Kumo-Forecast"},
        ]
