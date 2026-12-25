# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Implementation of TinyTimeMixer for forecasting."""

__author__ = ["ajati", "wgifford", "vijaye12", "geetu040"]
# ajati, wgifford, vijaye12 for ibm-granite code

import warnings
from copy import deepcopy
from operator import attrgetter

import numpy as np
import pandas as pd
from skbase.utils.stdout_mute import StdoutMute
from sklearn.preprocessing import StandardScaler

from sktime.forecasting.base import BaseForecaster, ForecastingHorizon
from sktime.split import temporal_train_test_split
from sktime.utils.dependencies import _check_soft_dependencies, _safe_import
from sktime.utils.singleton import _multiton
from sktime.utils.warnings import warn

torch = _safe_import("torch")
Dataset = _safe_import("torch.utils.data.Dataset")

_FREQUENCY_TOKEN_MAP = {
    "oov": 0,
    "min": 1,
    "2min": 2,
    "5min": 3,
    "10min": 4,
    "15min": 5,
    "30min": 6,
    "h": 7,
    "d": 8,
    "w": 9,
}


class TinyTimeMixerForecaster(BaseForecaster):
    """
    TinyTimeMixer Forecaster for Zero-Shot Forecasting of Multivariate Time Series.

    Wrapping implementation in [1]_ of method proposed in [2]_. See [3]_
    for tutorial by creators.

    TinyTimeMixer (TTM) are compact pre-trained models for Time-Series Forecasting,
    open-sourced by IBM Research. With less than 1 Million parameters, TTM introduces
    the notion of the first-ever "tiny" pre-trained models for Time-Series Forecasting.

    **Fit Strategies: Full, Minimal, and Zero-shot**

    This model supports three fit strategies: *zero-shot* for direct predictions without
    training, *minimal* fine-tuning for lightweight adaptation to new data, and *full*
    fine-tuning for comprehensive model training. The selected strategy is determined
    by the model's fit_strategy parameter

    **Initialization Process**:

    1. **Model Path**: The ``model_path`` parameter points to a local folder or
       Hugging Face repo that contains both *configuration files*
       and *pretrained weights*. Public TinyTimeMixer checkpoints are available
       for the R1 [4]_, R2 [5]_, research R2 [6]_, and R3 [7]_ model families.

    2. **Default Configuration**: The model loads its default configuration from the
       *configuration files*.

    3. **Custom Configuration**: Users can provide a custom configuration via the
       ``config`` parameter during model initialization.

    4. **Configuration Override**: If custom configuration is provided,
       it overrides the default configuration.

    5. **Forecasting Horizon**: If ``revision=None``, the forecasting horizon
       (``fh``) specified during ``fit`` is used to select a compatible
       checkpoint revision. For prediction, the requested horizon must fit
       within the loaded model's ``config.prediction_length``.

    6. **Model Architecture**: The final configuration is used to construct the
       *model architecture*.

    7. **Pretrained Weights**: *pretrained weights* are loaded from the ``model_path``,
       these weights are then aligned and loaded into the *model architecture*.

    8. **Weight Alignment**: However sometimes, *pretrained weights* do not align with
       the *model architecture*, because the config was changed which created a
       *model architecture* of different size than the default one.
       This causes some of the weights in *model architecture* to be reinitialized
       randomly instead of using the pre-trained weights.

    **Training Strategies**:

    - **Zero-shot Forecasting**: When all the *pre-trained weights* are correctly
      aligned with the *model architecture*, fine-tuing part is bypassed and
      the model preforms zero-short forecasting.

    - **Minimal Fine-tuning**: When not all the *pre-trained weights* are correctly
      aligned with the *model architecture*, rather some weights are re-initialized,
      these re-initialized weights are fine-tuned on the provided data.

    - **Full Fine-tuning**:  The model is *fully fine-tuned* on new data, updating *all
      parameters*. This approach offers maximum adaptation to the dataset but requires
      more computational resources.

    **Exogenous Variables Support**

    TTM supports exogenous variables (external factors) that can improve
    forecasting accuracy. The model accepts exogenous variables that are
    known for both the historical period and the future forecasting horizon.

    When using exogenous variables:

    - ``X`` must be passed to both ``fit`` and ``predict``. In ``predict``, it must
      cover every time point up to the end of the forecasting horizon, also if the
      horizon has gaps. Its columns are matched by name.
    - The weights that mix ``X`` into the forecasts are not pretrained. If
      ``fit_strategy="minimal"``, only these weights are trained, and if
      ``fit_strategy="zero-shot"``, ``X`` is ignored.
    - The columns of ``y``, followed by those of ``X``, are the channels of the model.
      Losses and metrics of the training refer to scaled values. The channel mixing
      can be changed via ``config``, for example by ``decoder_mode="mix_channel"``
      or ``fcm_use_mixer=True``.

    Parameters
    ----------
    model_path : str, default="ibm/TTM"
        Path to the Hugging Face model to use for forecasting.
        This can be either:

        - The name of a Hugging Face repository, for example
          ``"ibm-research/ttm-r3"`` [7]_. Related checkpoints are listed in
          the TinyTimeMixer [8]_, Granite time series [9]_, and IBM Research
          time series [10]_ collections.

        - A local path to a folder containing model files in a format supported
          by transformers. In this case, ensure that the directory contains all
          necessary files (e.g., configuration, tokenizer, and model weights).

        - If this parameter is *None*, fit_strategy should be *full* to allow
          training a randomly initialized model from the provided or default
          config, else ValueError is raised.

    revision : str or None, default="main"
        Revision of the model to use:

        - None: Automatically select a compatible revision based on the
          training context length and forecasting horizon.

        - "main": Load the main branch of the selected checkpoint.

        - A checkpoint branch name such as "52-16-ft-r2.1" can be used to load
          a specific TinyTimeMixer variant.

        This param becomes irrelevant when model_path is None.

    device : str, default="cpu"
        Device for model inference and fine-tuning, for example ``"cpu"``,
        ``"cuda"``, ``"cuda:0"``, or ``"auto"``. ``"auto"`` is passed to
        transformers ``device_map`` and selects an available accelerator.

    freq : str or None, default=None
        Frequency to pass to models that use resolution prefix tuning,
        such as TTM-R2 [5]_ and research R2 [6]_. If ``None``, the frequency
        is inferred from the forecasting horizon or time index where possible,
        and falls back to the
        out-of-vocabulary token.

    verbose : bool, default=False
        If True, show training output from ``transformers.Trainer``.

    validation_split : float, default=0.2
        Fraction of the data to use for validation

    config : dict or None, default={}
        Configuration to use for the model. See the ``transformers``
        documentation for details. The provided configuration must be valid for
        the selected TinyTimeMixer model architecture.
        Configuration inherits from `transformers.PretrainedConfig` and can
        be used to control the model outputs.

        context_length (`int`, *optional*, defaults to 64)
            The context/history length for the input sequence.
        patch_length (`int`, *optional*, defaults to 8)
            The patch length for the input sequence.
        num_input_channels (`int`):
            Number of input variates. For Univariate, set it to 1.
        patch_stride (`int`, *optional*, defaults to 8):
            Amount of points to stride. If its value is same as
            patch_length, we get non-overlapping patches.
        d_model (`int`, *optional*, defaults to 16):
            Hidden feature size of the model.
        prediction_length (`int`, *optional*, defaults to 16)
            Number of time steps to forecast for a forecasting task. Also
            known as the Forecast Horizon.
        num_parallel_samples (`int`, *optional*, defaults to 100):
            The number of samples to generate in parallel for probabilistic
            forecast.
        expansion_factor (`int`, *optional*, defaults to 2):
            Expansion factor to use inside MLP. Recommended range is 2-5.
            Larger value indicates more complex model.
        num_layers (`int`, *optional*, defaults to 3):
            Number of layers to use. Recommended range is 3-15. Larger value
            indicates more complex model.
        dropout (`float`, *optional*, defaults to 0.2):
            The dropout probability the `TinyTimeMixer` backbone.
            Recommended range is 0.2-0.7
        mode (`str`, *optional*, defaults to `"common_channel"`):
            Mixer Mode. Determines how to process the channels. Allowed
            values: "common_channel", "mix_channel". In "common_channel"
            mode, we follow Channel-independent modelling with no explicit
            channel-mixing. Channel mixing happens in an implicit manner via
            shared weights across channels. (preferred first approach) In
            "mix_channel" mode, we follow explicit channel-mixing in
            addition to patch and feature mixer. (preferred approach when
            channel correlations are very important to model)
        gated_attn (`bool`, *optional*, defaults to `True`):
            Enable Gated Attention.
        norm_mlp (`str`, *optional*, defaults to `"LayerNorm"`):
            Normalization layer (BatchNorm or LayerNorm).
        self_attn (`bool`, *optional*, defaults to `False`):
            Enable Tiny self attention across patches. This can be enabled
            when the output of Vanilla TinyTimeMixer with gated attention is
            not satisfactory. Enabling this leads to explicit pair-wise
            attention and modelling across patches.
        self_attn_heads (`int`, *optional*, defaults to 1):
            Number of self-attention heads. Works only when `self_attn` is
            set to `True`.
        use_positional_encoding (`bool`, *optional*, defaults to `False`):
            Enable the use of positional embedding for the tiny
            self-attention layers. Works only when `self_attn` is set to
            `True`.
        positional_encoding_type (`str`, *optional*, defaults to `"sincos"`):
            Positional encodings. Options `"random"` and `"sincos"` are
            supported. Works only when `use_positional_encoding` is set to
            `True`
        scaling (`string` or `bool`, *optional*, defaults to `"std"`):
            Whether to scale the input targets via "mean" scaler, "std"
            scaler or no scaler if `None`. If `True`, the scaler is set to
            "mean".
        loss (`string`, *optional*, defaults to `"mse"`):
            The loss function to finetune or pretrain the the model. Allowed
            values are "mse" or "mae" or "pinball" or "huber". Use pinball
            loss for probabilistic forecasts of different quantiles.
            Distribution head (nll) is currently disabled and not allowed.
        init_std (`float`, *optional*, defaults to 0.02):
            The standard deviation of the truncated normal weight
            initialization distribution.
        post_init (`bool`, *optional*, defaults to `False`):
            Whether to use custom weight initialization from `transformers`
            library, or the default initialization in `PyTorch`. Setting it
            to `False` performs `PyTorch` weight initialization.
        norm_eps (`float`, *optional*, defaults to 1e-05):
            A value added to the denominator for numerical stability of
            normalization.
        adaptive_patching_levels (`int`, *optional*, defaults to 0):
            If adaptive_patching_levels is i, then we will have i levels
            with each level having n_layers. Level id starts with 0.
            num_patches at level i will be multipled by (2^i) and
            num_features at level i will be divided by (2^i). For Ex. if
            adaptive_patching_levels is 3 - then we will have 3 levels:

            * level 2: ``num_features//(2^2), num_patches*(2^2)``
            * level 1: ``num_features//(2^1), num_patches*(2^1)``
            * level 0: ``num_features//(2^0), num_patches*(2^0)``

            adaptive_patching_levels = 1 is same as one level PatchTSMixer.
            This module gets disabled when adaptive_patching_levels is 0 or
            neg value. Defaults to 0 (off mode).
        resolution_prefix_tuning (`bool`, *optional*, defaults to `False`):
            Enable if your dataloader has time resolution information as
            defined in `get_freq_mapping` function in
            `modelling_tinytimemixer`.
        frequency_token_vocab_size (`int`, *optional*, defaults to 5):
            Vocab size to use when resolution_prefix_tuning is enabled.
        head_dropout (`float`, *optional*, defaults to 0.2):
            The dropout probability the `TinyTimeMixer` head.
        distribution_output (`string`, *optional*, defaults to `"student_t"`):
            The distribution emission head for the model when loss is "nll".
            Could be either "student_t", "normal" or "negative_binomial".
        prediction_channel_indices (`list`, *optional*):
            List of channel indices to forecast. If None, forecast all
            channels. Target data is expected to have all channels and we
            explicitly filter the channels in prediction and target before
            loss computation. Please provide the indices in sorted ascending
            order.
        exogenous_channel_indices (`list`, *optional*):
            List of channel indices whose values are known in the forecast
            period. Please provide the indices in sorted ascending order.
        decoder_num_layers (`int`, *optional*, defaults to 8):
            Number of layers to use in decoder
        decoder_d_model(`int`, *optional*, defaults to 16):
            Defines the hidden feature size of the decoder.
        decoder_adaptive_patching_levels (`int`, *optional*, defaults to 0):
            Adaptive Patching levels for decoder. Preferable to set it to 0
            for decoder to keep it light weight.
        decoder_raw_residual (`bool`, *optional*, defaults to `False`):
            Flag to enable merging of raw embedding with encoder embedding
            for decoder input. Defaults to False.
        decoder_mode (`string`, *optional*, defaults to `"common_channel"`):
            Decoder channel mode. Use `"common_channel" for
            channel-independent modelling and `"mix_channel"` for
            channel-mixing modelling
        use_decoder (`bool`, *optional*, defaults to `True`):
            Enable to use decoder.
        enable_forecast_channel_mixing (`bool`, *optional*, defaults to `False`):
            Enable if we want to reconcile forecasts across all channels and
            also to enable exogenous infusion, if you have them.
        fcm_gated_attn (`bool`, *optional*, defaults to `True`):
            Enable gated attention in forecast channel mixing block.
        fcm_context_length (`int`, *optional*, defaults to `1):
            Surrounding context length to use. For Ex. If we want to
            consider 2 lag point before and after a data point, provide
            value 2 for `fcm_context_length`
        fcm_use_mixer (`bool`, *optional*, defaults to `True`):
            Enable Mixing in forecast channel mixing block.
        fcm_mix_layers (`int`, *optional*, defaults to 2):
            Number of mixer layers to use if fcm_use_mixer is enabled
        fcm_prepend_past (`bool`, *optional*, defaults to `True`):
            Prepend last context for forecast reconciliation
        fcm_prepend_past_offset  (`int`, *optional*, defaults to None):
        categorical_vocab_size_list (`list`, *optional*):
            List of vocab size for all the tokenized categorical variables
            to use. Pass it in the same order as used in the foreward call
            param `static_categorical_values`.
        prediction_filter_length (`int`,*optional*, defaults to None):
            Actual length in the prediction output to use for loss
            calculations.

    training_args : dict or None, default={}
        Training arguments to use for the model. See ``transformers.TrainingArguments``
        for details [11]_.
        Note that the ``output_dir`` argument is required.

    compute_metrics : list, default=[]
        List of metrics to compute during training. See ``transformers.Trainer``
        for details.

    callbacks : list, default=None
        List of callbacks to use during training. See ``transformers.Trainer``

    broadcasting : bool, default=False
        if True, multiindex data input will be broadcasted to single series.
        For each single series, one copy of this forecaster will try to
        fit and predict on it. The broadcasting is happening inside automatically,
        from the outerside api perspective, the input and output are the same,
        only one multiindex output from ``predict``.

    use_source_package : bool, default=False
        If True, the model and configuration will be loaded directly from the source
        package ``tsfm_public.models.tinytimemixer``. This is useful if you
        want to bypass the local version of the package or when working in an
        environment where the latest updates from the source package are needed.
        If False, the model and configuration will be loaded from the local
        version of package maintained in sktime because of model's unavailability
        on pypi.
        To install the source package, follow the instructions here [1]_.

    fit_strategy : str, default="minimal"
        Strategy to use for fitting (fine-tuning) the model. This can be one of
        the following:
        - "zero-shot": Uses pre-trained model as it is. If model path is *None*
          with this strategy, ValueError is raised.
        - "minimal": Fine-tunes only a small subset of the model parameters,
          allowing for quick adaptation with limited computational resources.
          If model path is *None* with this strategy, ValueError is raised.
        - "full": Fine-tunes all model parameters, which may result in better
          performance but requires more computational power and time. Allows
          model path to be *None*.

    padding_mask : str, default="observed"
        Controls how synthetic padding is masked when the input history
        is shorter than the model's ``context_length``. Missing history is
        left-padded with zeros. This can be one of the following:

        - "observed": Marks the padded zeros as observed, matching
          Granite-TSFM's preprocessing (``past_observed_mask`` built with
          ``~np.isnan``, so numeric zeros count as observed). Pretrained
          TinyTimeMixer checkpoints were trained under these semantics,
          so this is required to reproduce Granite-TSFM's forecasts and
          is the only valid option when ``fit_strategy="zero-shot"``.

        - "unobserved": Marks the padded zeros as unobserved, so they
          are not treated as part of the observed series. This does
          not match how public checkpoints were pretrained, and is only
          valid when ``fit_strategy`` is ``"minimal"`` or ``"full"``, so
          the model can be fine-tuned under these mask semantics;
          otherwise a ValueError is raised.

    References
    ----------
    .. [1] https://github.com/ibm-granite/granite-tsfm/
    .. [2] Ekambaram, V., Jati, A., Dayama, P., Mukherjee, S.,
           Nguyen, N.H., Gifford, W.M., Reddy, C. and Kalagnanam, J., 2024.
           Tiny Time Mixers (TTMs): Fast Pre-trained Models for Enhanced
           Zero/Few-Shot Forecasting of Multivariate Time Series. CoRR.
    .. [3] https://github.com/ibm-granite/granite-tsfm/tree/main/notebooks
    .. [4] https://huggingface.co/ibm-granite/granite-timeseries-ttm-r1
    .. [5] https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2
    .. [6] https://huggingface.co/ibm-research/ttm-research-r2
    .. [7] https://huggingface.co/ibm-research/ttm-r3
    .. [8] https://huggingface.co/collections/geetu040/tinytimemixer
    .. [9] https://huggingface.co/collections/ibm-granite/granite-time-series
    .. [10] https://huggingface.co/collections/ibm-research/time-series-models
    .. [11] https://huggingface.co/docs/transformers/v5.14.0/en/main_classes/trainer#transformers.TrainingArguments

    Examples
    --------
    Zero-shot forecasting with a pretrained TinyTimeMixer R3 checkpoint [7]_.
    Other supported public checkpoints include R1 [4]_, R2 [5]_, and research
    R2 [6]_ variants:

    >>> from sktime.forecasting.ttm import TinyTimeMixerForecaster
    >>> from sktime.datasets import load_airline
    >>> y = load_airline()
    >>> forecaster = TinyTimeMixerForecaster(
    ...     model_path="ibm-research/ttm-r3",
    ...     # Other supported public checkpoints include:
    ...     # model_path="ibm-granite/granite-timeseries-ttm-r1",
    ...     # model_path="ibm-granite/granite-timeseries-ttm-r2",
    ...     # model_path="ibm-granite/granite-timeseries-ttm-r2",
    ...     # revision="52-16-ft-r2.1",
    ...     # model_path="ibm-research/ttm-research-r2",
    ... )
    >>> forecaster.fit(y)
    TinyTimeMixerForecaster(...)
    >>> y_pred = forecaster.predict(fh=3)

    Automatically select the best compatible model revision from the context
    length and prediction length:

    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.ttm import TinyTimeMixerForecaster
    >>> y = load_airline()
    >>> forecaster = TinyTimeMixerForecaster(
    ...     model_path="ibm-research/ttm-r3",
    ...     revision=None,
    ... )
    >>> forecaster.fit(y, fh=3)
    TinyTimeMixerForecaster(...)
    >>> y_pred = forecaster.predict()

    Forecasting with exogenous variables known during training and prediction:

    >>> from sktime.forecasting.ttm import TinyTimeMixerForecaster
    >>> from sktime.datasets import load_longley
    >>> from sktime.split import temporal_train_test_split
    >>> y, X = load_longley()
    >>> y_train, _, X_train, X_future = temporal_train_test_split(y, X, test_size=2)
    >>> forecaster = TinyTimeMixerForecaster(
    ...     model_path="ibm-research/ttm-r3",
    ...     training_args={
    ...         "max_steps": 10,
    ...         "output_dir": "test_output",
    ...         "per_device_train_batch_size": 4,
    ...         "report_to": "none",
    ...     },
    ... )
    >>> forecaster.fit(y_train, X=X_train, fh=2)
    TinyTimeMixerForecaster(...)
    >>> y_pred = forecaster.predict(X=X_future)

    Minimal fine-tuning updates only parameters that are not loaded from the
    checkpoint, for example when the supplied configuration changes the model
    shape:

    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.ttm import TinyTimeMixerForecaster
    >>> y = load_airline()
    >>> forecaster = TinyTimeMixerForecaster(
    ...     model_path="ibm-research/ttm-r3",
    ...     fit_strategy="minimal",
    ...     config={
    ...         "context_length": 24,
    ...         "trend_patch_length": 6,
    ...         "trend_patch_stride": 6,
    ...         "prediction_length": 12,
    ...     },
    ...     training_args={
    ...         "max_steps": 10,
    ...         "output_dir": "test_output",
    ...         "per_device_train_batch_size": 4,
    ...         "report_to": "none",
    ...     },
    ... )
    >>> forecaster.fit(y)
    TinyTimeMixerForecaster(...)
    >>> y_pred = forecaster.predict(fh=3)

    Initialize a random model when ``model_path`` is ``None``
    and preform full fine-tuning:

    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.ttm import TinyTimeMixerForecaster
    >>> y = load_airline()
    >>> forecaster = TinyTimeMixerForecaster(
    ...     model_path=None,
    ...     fit_strategy="full",
    ...     training_args={
    ...         "max_steps": 10,
    ...         "output_dir": "test_output",
    ...         "per_device_train_batch_size": 4,
    ...         "report_to": "none",
    ...     },
    ... )
    >>> forecaster.fit(y)
    TinyTimeMixerForecaster(...)
    >>> y_pred = forecaster.predict(fh=3)

    Pretrain on panel data before fitting to the target forecasting series:

    >>> from sktime.forecasting.ttm import TinyTimeMixerForecaster
    >>> from sktime.datasets import load_airline, load_tecator
    >>> y = load_airline()
    >>> y_panel = load_tecator(
    ...     return_type="pd-multiindex",
    ...     return_X_y=False,
    ... )
    >>> y_panel.drop(["class_val"], axis=1, inplace=True)
    >>> forecaster = TinyTimeMixerForecaster(
    ...     model_path="ibm-research/ttm-r3",
    ...     fit_strategy="full",
    ...     training_args={
    ...         "max_steps": 10,
    ...         "output_dir": "test_output",
    ...         "per_device_train_batch_size": 4,
    ...         "report_to": "none",
    ...     },
    ... )
    >>> forecaster.pretrain(y_panel)
    TinyTimeMixerForecaster(...)
    >>> forecaster.fit(y)
    TinyTimeMixerForecaster(...)
    >>> y_pred = forecaster.predict(fh=3)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["ajati", "wgifford", "vijaye12", "geetu040"],
        # ajati, wgifford, vijaye12 for ibm-granite code
        "maintainers": ["geetu040"],
        "python_dependencies": ["transformers", "torch", "accelerate>=0.26.0"],
        # estimator type
        # --------------
        "category": ["deep_learning", "foundation_model"],
        "X_inner_mtype": "pd.DataFrame",
        "y_inner_mtype": "pd.DataFrame",
        "capability:multivariate": True,
        "capability:exogenous": True,
        "capability:non_contiguous_X": False,
        "requires-fh-in-fit": False,
        "X-y-must-have-same-index": True,
        "enforce_index_type": None,
        "capability:missing_values": False,
        "capability:insample": False,
        "capability:pred_int": False,
        "capability:pred_int:insample": False,
        "capability:unequal_length": True,
        "property:randomness": "stochastic",
        "capability:random_state": False,
        "capability:pretrain": True,
        # testing configuration
        # ---------------------
        "tests:vm": True,
        "tests:specific": ["sktime.forecasting.tests.test_ttm"],
        "tests:libs": ["sktime.libs.granite_ttm"],
        # Shorthands
        # ----------
        "shorthands": {
            # TTM.
            "ttm": 'TinyTimeMixerForecaster(fit_strategy="zero-shot")',
            # TTM r1.
            "ttm_r1": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r1", '
                'fit_strategy="zero-shot")'
            ),
            "ttm_r1_512_96": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r1", '
                'revision="main", fit_strategy="zero-shot")'
            ),
            "ttm_r1_1024_96": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r1", '
                'revision="1024_96_v1", fit_strategy="zero-shot")'
            ),
            # TTM r2.
            "ttm_r2": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'fit_strategy="zero-shot")'
            ),
            "ttm_r2_512_96": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="main", fit_strategy="zero-shot")'
            ),
            "ttm_r2_512_192": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="512-192-r2", fit_strategy="zero-shot")'
            ),
            "ttm_r2_512_336": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="512-336-r2", fit_strategy="zero-shot")'
            ),
            "ttm_r2_512_720": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="512-720-r2", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1024_96": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="1024-96-r2", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1024_192": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="1024-192-r2", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1024_336": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="1024-336-r2", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1024_720": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="1024-720-r2", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1536_96": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="1536-96-r2", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1536_192": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="1536-192-r2", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1536_336": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="1536-336-r2", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1536_720": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="1536-720-r2", fit_strategy="zero-shot")'
            ),
            # TTM r2.1. Same Hub repo as r2, selected by revision.
            "ttm_r2_1_52_16": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="52-16-ft-r2.1", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1_52_16_l1": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="52-16-ft-l1-r2.1", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1_90_30": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="90-30-ft-r2.1", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1_90_30_l1": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="90-30-ft-l1-r2.1", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1_512_48": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="512-48-ft-r2.1", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1_512_48_l1": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="512-48-ft-l1-r2.1", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1_512_96": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="512-96-ft-r2.1", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1_512_96_l1": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="512-96-ft-l1-r2.1", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1_180_60_l1": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="180-60-ft-l1-r2.1", fit_strategy="zero-shot")'
            ),
            "ttm_r2_1_360_60_l1": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r2", '
                'revision="360-60-ft-l1-r2.1", fit_strategy="zero-shot")'
            ),
            # TTM r3.
            "ttm_r3": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'fit_strategy="zero-shot")'
            ),
            "ttm_r3_52_16": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="52-16-dec-52-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_52_16_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="52-16-dec-52-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_90_30": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="90-30-dec-90-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_90_30_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="90-30-dec-90-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_156_16": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="156-16-dec-52-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_156_16_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="156-16-dec-52-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_180_60": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="180-60-dec-180-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_180_60_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="180-60-dec-180-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_360_60": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="360-60-dec-360-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_360_60_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="360-60-dec-360-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_512_30": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="512-30-dec-90-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_512_30_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="512-30-dec-90-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_512_48": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="512-48-dec-512-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_512_48_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="512-48-dec-512-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_512_96": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="512-96-dec-512-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_512_96_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="512-96-dec-512-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_512_336": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="512-336-dec-512-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_512_336_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="512-336-dec-512-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_768_48": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="768-48-dec-512-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_768_48_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="768-48-dec-512-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_1024_48": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="1024-48-dec-512-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_1024_48_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="1024-48-dec-512-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_1024_96": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="1024-96-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_1024_96_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="1024-96-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_1024_720": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="1024-720-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_1024_720_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="1024-720-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_1536_96": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="1536-96-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_1536_96_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="1536-96-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_1536_720": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="1536-720-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_1536_720_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="1536-720-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_2048_96": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="2048-96-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_2048_96_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="2048-96-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_2048_720": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="2048-720-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_2048_720_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="2048-720-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_2560_96": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="2560-96-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_2560_96_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="2560-96-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_2560_720": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="2560-720-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_2560_720_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="2560-720-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_3072_96": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="3072-96-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_3072_96_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="3072-96-lite-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_3072_720": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="3072-720-r3", fit_strategy="zero-shot")'
            ),
            "ttm_r3_3072_720_lite": (
                "TinyTimeMixerForecaster("
                'model_path="ibm-granite/granite-timeseries-ttm-r3", '
                'revision="3072-720-lite-r3", fit_strategy="zero-shot")'
            ),
        },
    }

    def __init__(
        self,
        model_path="ibm/TTM",
        revision="main",
        validation_split=0.2,
        config=None,
        training_args=None,
        compute_metrics=None,
        callbacks=None,
        broadcasting=False,
        use_source_package=False,
        fit_strategy="minimal",
        device="cpu",
        freq=None,
        verbose=False,
        padding_mask="observed",
    ):
        self.model_path = model_path
        self.revision = revision
        self.device = device
        self.freq = freq
        self._freq = None
        self._freq_token = None
        self.verbose = verbose
        self.config = config
        self._config = config if config is not None else {}
        self.training_args = training_args
        self._training_args = training_args if training_args is not None else {}
        self.validation_split = validation_split
        self.compute_metrics = compute_metrics
        self.callbacks = callbacks
        self.broadcasting = broadcasting
        self.use_source_package = use_source_package
        self.fit_strategy = fit_strategy
        self.padding_mask = padding_mask
        super().__init__()

        if self.broadcasting:
            self.set_tags(
                **{
                    "y_inner_mtype": "pd.DataFrame",
                    "X_inner_mtype": "pd.DataFrame",
                }
            )
        if self.fit_strategy == "zero-shot":
            # the weights that mix X into the forecasts have to be trained
            self.set_tags(**{"capability:exogenous": False})

    def __post_init__(self):
        """Post-init constructor logic, can be used by inheriting classes.

        This method should be used for:

        * parameter validation
        * initialization logic beyond self.param = param
        * any soft dependency imports in the constructor
        """
        if self.padding_mask not in ("observed", "unobserved"):
            raise ValueError(
                "padding_mask must be one of 'observed' or 'unobserved', "
                f"but found {self.padding_mask!r}."
            )

        if self.padding_mask == "unobserved" and self.fit_strategy == "zero-shot":
            raise ValueError(
                "padding_mask='unobserved' requires fine-tuning the model, "
                "because pretrained TinyTimeMixer checkpoints were trained "
                "with synthetic padding marked as observed (Granite-TSFM "
                "semantics). Using 'unobserved' padding with fit_strategy="
                "'zero-shot' would shift inference preprocessing away from "
                "training preprocessing and produce incorrect forecasts. "
                "Set fit_strategy to 'minimal' or 'full' to fine-tune the "
                "model under the new mask semantics, or use "
                "padding_mask='observed' (the default)."
            )

    def _pretrain(self, y, X=None, fh=None):
        """Pretrain forecaster on panel/global data (first batch).

        private _pretrain containing the core logic, called from pretrain

        Writes to self:
            Sets pretrained model attributes ending in "_".

        Parameters
        ----------
        y : pd.DataFrame with MultiIndex (guaranteed Panel or Hierarchical)
            Panel or hierarchical time series data to pretrain on.
            The last index level is time, all other levels identify instances.
        X : pd.DataFrame, optional (default=None)
            Exogenous time series.
        fh : ForecastingHorizon or None, optional (default=None)
            Forecasting horizon.

        Returns
        -------
        self : reference to self
        """
        return self._fit_or_pretrain(y=y, X=X, fh=fh)

    def _fit(self, y, X=None, fh=None):
        """Fit forecaster to training data.

        private _fit containing the core logic, called from fit

        Writes to self:
            Sets fitted model attributes ending in "_".

        Parameters
        ----------
        y : sktime time series object
            guaranteed to be of a type in self.get_tag("y_inner_mtype")
            Time series to which to fit the forecaster.

            * if self.get_tag("capability:multivariate")==False:
              guaranteed to be univariate (e.g., single-column for DataFrame)
            * if self.get_tag("capability:multivariate")==True: no restrictions apply,
              the method should handle uni- and multivariate y appropriately

        fh : guaranteed to be ForecastingHorizon or None, optional (default=None)
            The forecasting horizon with the steps ahead to predict.
            Required (non-optional) here if self.get_tag("requires-fh-in-fit")==True
            Otherwise, if not passed in _fit, guaranteed to be passed in _predict
        X :  sktime time series object, optional (default=None)
            guaranteed to be of an mtype in self.get_tag("X_inner_mtype")
            Exogeneous time series to fit to.

        Returns
        -------
        self : reference to self
        """
        self._cur_y = y
        self._cur_X = X
        return self._fit_or_pretrain(y=y, X=X, fh=fh)

    def _fit_or_pretrain(self, y, X=None, fh=None):
        """Load and optionally train the TTM model for fit or pretrain.

        This contains the common logic used by ``_fit`` and ``_pretrain``.
        It resolves the frequency token and model revision, loads or initializes
        the cached TinyTimeMixer model, prepares train/evaluation datasets, and
        runs ``transformers.Trainer`` when the selected ``fit_strategy`` leaves
        trainable parameters.

        The fitted/pretrained model state produced here is consumed by
        ``_predict``. In particular, the method sets ``self.model_``,
        ``self._freq_token``, and ``self._revision`` so prediction can construct
        padded/truncated context windows, optional exogenous future values, and
        frequency-token inputs for the loaded model.

        Parameters
        ----------
        y : sktime time series object
            Target series used for fitting or pretraining. For ``_pretrain``,
            this may be panel or hierarchical data with the last index level
            representing time and preceding levels identifying instances.
        X : sktime time series object, optional (default=None)
            Exogenous time series aligned with ``y``. If provided, it is split
            consistently with ``y`` for validation and passed to the PyTorch
            dataset used by the trainer.
        fh : ForecastingHorizon or None, optional (default=None)
            Forecasting horizon used to resolve automatic model revisions and
            later consumed by prediction. Required when ``revision=None``.
        """
        self._freq, self._freq_token = self._resolve_freq(y=y, fh=fh)
        self._revision = self._resolve_revision(y=y, fh=fh)
        self._config = self._resolve_config(y=y, X=X)

        pretrained_model = getattr(self, "model_", None)
        self.model_ = _CachedTinyTimeMixer(
            key=self._get_unique_key(),
            model_path=self.model_path,
            revision=self._revision,
            device=self.device,
            user_config=self._config,
            use_source_package=self.use_source_package,
            fit_strategy=self.fit_strategy,
        ).load()

        if not self.model_.config.resolution_prefix_tuning:
            self._freq_token = None

        if X is not None:
            # the cached model is shared with other forecasters, so train a copy of it
            self.model_ = deepcopy(self.model_)
            lengths = attrgetter("config.context_length", "config.prediction_length")
            # models of other lengths come from another checkpoint: do not mix them
            if pretrained_model and lengths(pretrained_model) == lengths(self.model_):
                # pretrain does not take X, so its model has fewer channels, and
                # weights whose shape depends on that number cannot be used
                weights = self.model_.state_dict()
                for name, weight in pretrained_model.state_dict().items():
                    if name in weights and weight.shape == weights[name].shape:
                        weights[name].copy_(weight)
            self._y_scaler = StandardScaler().fit(y.values)
            self._X_scaler = StandardScaler().fit(X.loc[y.index].values)
            y, X = self._to_channels(y, X)

        if not any(param.requires_grad for param in self.model_.parameters()):
            return

        if self.validation_split is not None:
            y_train, y_eval = temporal_train_test_split(
                y, test_size=self.validation_split
            )
            # Handle exogenous variables split if provided
            X_train, X_eval = None, None
            if X is not None:
                X_train, X_eval = temporal_train_test_split(
                    X, test_size=self.validation_split
                )
        else:
            y_train = y
            y_eval = None
            X_train = X
            X_eval = None

        train = PyTorchDataset(
            y=y_train,
            context_length=self.model_.config.context_length,
            prediction_length=self.model_.config.prediction_length,
            X=X_train,
            frequency_token=self._freq_token,
        )

        eval = None
        if self.validation_split is not None:
            eval = PyTorchDataset(
                y=y_eval,
                context_length=self.model_.config.context_length,
                prediction_length=self.model_.config.prediction_length,
                X=X_eval,
                frequency_token=self._freq_token,
            )

        from transformers import Trainer, TrainingArguments

        # Get Training Configuration
        training_args = TrainingArguments(**self._training_args)

        # Get the Trainer
        trainer = Trainer(
            model=self.model_,
            args=training_args,
            train_dataset=train,
            eval_dataset=eval,
            compute_metrics=self.compute_metrics,
            callbacks=self.callbacks,
        )

        if self.verbose:
            trainer.train()
        else:
            with StdoutMute() as _:
                trainer.train()

        # Get the model
        self.model_ = trainer.model

    def _resolve_freq(self, y, fh=None):
        freq = self.freq or getattr(fh, "freq", None) or _infer_index_frequency(y.index)
        freq_token = _map_frequency_token(freq)
        return freq, freq_token

    def _resolve_revision(self, y, fh=None):
        if self.revision is not None or self.model_path is None:
            return self.revision

        if fh is None:
            raise ValueError(
                "revision=None requires `fh` to be passed to `fit`, so the "
                "TinyTimeMixer revision can be selected from the requested "
                "forecasting horizon. Pass `fh` in `fit`, or set `revision` "
                "explicitly."
            )

        context_len = _get_context_length(y)
        horizon_len = fh.to_numpy().max()

        return _get_auto_revision(
            model_path=self.model_path,
            context_len=context_len,
            horizon_len=horizon_len,
        )

    def _resolve_config(self, y, X=None):
        """Return the user config, with a channel for each column of y and X."""
        config = self.config or {}
        if X is None:
            return config

        channels = set(range(y.shape[1] + X.shape[1]))
        targets = config.get("prediction_channel_indices") or range(y.shape[1])
        exogenous = config.get("exogenous_channel_indices") or channels - set(targets)
        return {
            **config,
            "num_input_channels": len(channels),
            "prediction_channel_indices": sorted(channels - set(exogenous)),
            "exogenous_channel_indices": sorted(exogenous),
            # without this, the model does not use the future values of X
            "enable_forecast_channel_mixing": True,
        }

    def _to_channels(self, y, X):
        """Standardize y and X, and name their columns by the channels of the model.

        Of X, only the time points of y and the columns seen in fit are used.
        """
        config = self.model_.config
        y_scaled = self._y_scaler.transform(y.values)
        X_scaled = self._X_scaler.transform(X.loc[y.index, self._cur_X.columns].values)
        return (
            pd.DataFrame(y_scaled, y.index, config.prediction_channel_indices),
            pd.DataFrame(X_scaled, y.index, config.exogenous_channel_indices),
        )

    def _get_unique_key(self):
        """Build cache key for the multiton model loader."""
        key = {
            "model_path": self.model_path,
            "revision": self._revision,
            "device": self.device,
            "config": self._config,
            "fit_strategy": self.fit_strategy,
            "use_source_package": self.use_source_package,
        }
        return str(sorted(key.items()))

    def _predict(self, fh, X=None):
        """Forecast time series at future horizon.

        private _predict containing the core logic, called from predict

        State required:
            Requires state to be "fitted".

        Accesses in self:
            Fitted model attributes ending in "_"
            self.cutoff

        Parameters
        ----------
        fh : guaranteed to be ForecastingHorizon or None, optional (default=None)
            The forecasting horizon with the steps ahead to predict.
            If not passed in _fit, guaranteed to be passed here
        X : sktime time series object, optional (default=None)
            guaranteed to be of an mtype in self.get_tag("X_inner_mtype")
            Exogeneous time series for the forecast

        Returns
        -------
        y_pred : sktime time series object
            should be of the same type as seen in _fit, as in "y_inner_mtype" tag
            Point predictions
        """
        import torch

        if fh is None:
            fh = self.fh
        fh = fh.to_relative(self.cutoff)

        max_fh = fh.to_numpy().max()
        prediction_length = self.model_.config.prediction_length
        if prediction_length < max_fh:
            raise ValueError(
                "The requested forecasting horizon is longer than the loaded "
                "TinyTimeMixer model can predict. The maximum requested "
                f"relative horizon is {max_fh}, but the model "
                f"prediction_length is {prediction_length}. Fit the forecaster "
                "with a longer fh, choose a model revision with a longer "
                "prediction_length, or provide a compatible config."
            )

        if (X is None) != (self._cur_X is None):
            raise ValueError("X must be passed to both fit and predict, or to neither.")

        _y = self._cur_y

        hist = np.expand_dims(_y.values, axis=0)

        if X is not None:
            past = pd.concat(self._to_channels(_y, self._cur_X), axis=1)
            hist = np.expand_dims(past.sort_index(axis=1).values, axis=0)

            steps = ForecastingHorizon(range(1, prediction_length + 1))
            index = steps.to_absolute_index(self.cutoff)
            if not index[:max_fh].isin(X.index).all():
                raise ValueError("X must cover every step up to the end of fh.")
            # the model needs values for its full prediction length, so the last row
            # of X is repeated, and the unknown values of y are replaced by 0
            X = X.reindex(index, method="ffill")
            future = pd.concat(self._to_channels(_y.reindex(index), X), axis=1)
            future = future.sort_index(axis=1).fillna(0).values[np.newaxis]

        # hist.shape: (batch_size, n_timestamps, n_cols)

        # truncate or pad to match sequence length
        past_values, observed_mask = _pad_truncate(
            hist,
            self.model_.config.context_length,
            mark_padding_observed=(self.padding_mask == "observed"),
        )

        if X is not None:
            past_values, future, loc, scale = _scale_window(
                past_values, future, observed=observed_mask == 1
            )

        past_values = (
            torch.tensor(past_values).to(self.model_.dtype).to(self.model_.device)
        )
        observed_mask = (
            torch.tensor(observed_mask).to(self.model_.dtype).to(self.model_.device)
        )

        # Handle exogenous variables if provided
        future_values = None
        if X is not None:
            future_values = torch.tensor(future).to(past_values)

        freq_token = None
        if self._freq_token is not None:
            freq_token = torch.tensor(
                [self._freq_token],
                dtype=torch.int,
                device=self.model_.device,
            )

        self.model_.eval()
        outputs = self.model_(
            past_values=past_values,
            past_observed_mask=observed_mask,
            future_values=future_values,
            freq_token=freq_token,
        )
        pred = outputs.prediction_outputs.detach().cpu().numpy()
        if X is not None:
            targets = self.model_.config.prediction_channel_indices
            pred = pred * scale[..., targets] + loc[..., targets]
            pred = np.expand_dims(self._y_scaler.inverse_transform(pred[0]), axis=0)

        # converting pred datatype

        if isinstance(_y.index, pd.MultiIndex):
            ins = np.array(
                list(np.unique(_y.index.droplevel(-1)).repeat(pred.shape[1]))
            )
            ins = [ins[..., i] for i in range(ins.shape[-1])] if ins.ndim > 1 else [ins]

            idx = (
                ForecastingHorizon(range(1, pred.shape[1] + 1), freq=self.fh.freq)
                .to_absolute(self._cutoff)
                ._values.tolist()
                * pred.shape[0]
            )
            index = pd.MultiIndex.from_arrays(
                ins + [idx],
                names=_y.index.names,
            )
        else:
            index = (
                ForecastingHorizon(range(1, pred.shape[1] + 1))
                .to_absolute(self._cutoff)
                ._values
            )

        pred = pd.DataFrame(
            # batch_size * num_timestams, n_cols
            pred.reshape(-1, pred.shape[-1]),
            index=index,
            columns=_y.columns,
        )

        absolute_horizons = fh.to_absolute_index(self.cutoff)
        dateindex = pred.index.get_level_values(-1).map(
            lambda x: x in absolute_horizons
        )
        pred = pred.loc[dateindex]
        pred.index.names = _y.index.names

        return pred

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.
            There are currently no reserved values for forecasters.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
            `create_test_instance` uses the first (or only) dictionary in `params`
        """
        common_params = {
            "config": {
                "context_length": 20,
                "prediction_length": 15,
                "num_patches": 5,
                "patch_length": 4,
                "patch_stride": 4,
                "d_model": 4,
                "num_layers": 1,
                "decoder_d_model": 4,
                "decoder_num_layers": 1,
                "expansion_factor": 1,
                "dropout": 0.0,
                "head_dropout": 0.0,
                "use_decoder": False,
                "loss": "mse",
            },
            "training_args": {
                "max_steps": 1,
                "output_dir": "test_output",
                "per_device_train_batch_size": 4,
                "report_to": "none",
            },
        }
        test_params = [
            {
                "model_path": "ibm-granite/granite-timeseries-ttm-r1",
                "revision": "main",
                "validation_split": 0.4,
                "fit_strategy": "minimal",
                **common_params,
            },
            {
                "model_path": None,
                "validation_split": 0.1,
                "fit_strategy": "full",
                "padding_mask": "unobserved",
                **common_params,
            },
        ]
        return test_params


def _scale_window(past_values, future_values, observed=True):
    """Scale past and future values by the mean and standard deviation of the past.

    TinyTimeMixer scales its context in this way to make forecasts, but mixes the
    future values of exogenous channels into these scaled forecasts as they are.
    So they have to be brought to the same scale before.

    Parameters
    ----------
    past_values, future_values : np.ndarray, shape (..., n_timepoints, n_channels)
        Standardized values. As a channel can be almost constant in ``past_values``,
        0.2 is used as lower bound of the standard deviation.
    observed : bool or np.ndarray, same shape as past_values
        Which of ``past_values`` to use for the mean and standard deviation.

    Returns
    -------
    past_values, future_values : np.ndarray
        Scaled values.
    loc, scale : np.ndarray, shape (..., 1, n_channels)
        Mean and standard deviation of ``past_values`` before scaling.
    """
    loc = past_values.mean(axis=-2, keepdims=True, where=observed)
    scale = past_values.std(axis=-2, keepdims=True, where=observed)
    scale = np.maximum(scale, 0.2)
    return (past_values - loc) / scale, (future_values - loc) / scale, loc, scale


def _pad_truncate(data, seq_len, pad_value=0, mark_padding_observed=True):
    """
    Pad or truncate a numpy array.

    Parameters
    ----------
    - data: numpy array of shape (batch_size, original_seq_len, n_dims)
    - seq_len: sequence length to pad or truncate to
    - pad_value: value to use for padding
    - mark_padding_observed: if True, synthetic padding positions are marked
      observed in the returned mask, matching Granite-TSFM preprocessing
      (``past_observed_mask`` built with ``~np.isnan``). If False, padding
      positions are marked unobserved.

    Returns
    -------
    - padded_data: array padded or truncated to (batch_size, seq_len, n_dims)
    - mask: mask indicating which positions are observed (1) or unobserved (0)
    """
    batch_size, original_seq_len, n_dims = data.shape

    # Truncate or pad each sequence in data
    if original_seq_len > seq_len:
        truncated_data = data[:, -seq_len:, :]
        mask = np.ones_like(truncated_data)
    else:
        truncated_data = np.pad(
            data,
            ((0, 0), (seq_len - original_seq_len, 0), (0, 0)),
            mode="constant",
            constant_values=pad_value,
        )
        if mark_padding_observed:
            # Granite-TSFM pads the input dataframe with numeric zeros and
            # then constructs ``past_observed_mask`` using ``~np.isnan``.
            # Consequently, its synthetic padding is observed by the model.
            # Match that behavior so short-history forecasts have the same
            # scaling and predictions as the source pipeline.
            mask = np.ones_like(truncated_data)
        else:
            mask = np.zeros_like(truncated_data)
            mask[:, -original_seq_len:, :] = 1

    return truncated_data, mask


def _infer_index_frequency(index):
    """Infer a pandas-style frequency string from an sktime index."""
    if isinstance(index, pd.MultiIndex):
        index = index.get_level_values(-1)

    freq = getattr(index, "freqstr", None)
    if freq is not None:
        return freq

    freq = getattr(getattr(index, "freq", None), "freqstr", None)
    if freq is not None:
        return freq

    inferred_freq = getattr(index, "inferred_freq", None)
    if inferred_freq is not None:
        return inferred_freq

    try:
        return pd.infer_freq(index)
    except (TypeError, ValueError):
        return None


def _map_frequency_token(freq):
    """Map a frequency value to the TTM frequency token vocabulary."""
    if freq is None:
        return _FREQUENCY_TOKEN_MAP["oov"]

    if isinstance(freq, (int, np.integer)):
        return int(freq)

    freq = str(freq)
    if freq in _FREQUENCY_TOKEN_MAP:
        return _FREQUENCY_TOKEN_MAP[freq]

    if freq.lower() in _FREQUENCY_TOKEN_MAP:
        return _FREQUENCY_TOKEN_MAP[freq.lower()]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            offset_freq = pd.tseries.frequencies.to_offset(freq).freqstr
    except (TypeError, ValueError):
        offset_freq = None

    if offset_freq in _FREQUENCY_TOKEN_MAP:
        return _FREQUENCY_TOKEN_MAP[offset_freq]
    if offset_freq is not None and offset_freq.lower() in _FREQUENCY_TOKEN_MAP:
        return _FREQUENCY_TOKEN_MAP[offset_freq.lower()]

    return _FREQUENCY_TOKEN_MAP["oov"]


def _get_context_length(y):
    """Return the per-series context length for univariate or panel data."""
    if isinstance(y.index, pd.MultiIndex):
        instance_levels = list(range(y.index.nlevels - 1))
        if instance_levels:
            return int(y.groupby(level=instance_levels, sort=False).size().max())

    return len(y)


def _get_auto_revision(model_path, context_len, horizon_len):
    """Return an auto-selected TTM revision.

    Selects the available Hugging Face branch with the smallest absolute
    distance from the requested context and horizon lengths.
    """
    _check_soft_dependencies(
        "huggingface-hub",
        severity="error",
        msg=(
            "revision=None requires the optional dependency "
            "`huggingface-hub` to inspect available TinyTimeMixer revisions. "
            "Please install `huggingface-hub`, or set `revision` explicitly."
        ),
    )
    from huggingface_hub import HfApi

    api = HfApi()
    refs = api.list_repo_refs(model_path, repo_type="model")
    available_revisions = [i.name for i in refs.branches]

    valid_revisions = []
    for revision in available_revisions:
        parts = revision.split("-")
        if len(parts) < 2:
            continue
        try:
            revision_context_len = int(parts[0])
            revision_horizon_len = int(parts[1])
        except ValueError:
            continue

        distance = int(
            abs(revision_context_len - context_len)
            + abs(revision_horizon_len - horizon_len)
        )

        valid_revisions.append(
            {
                "name": revision,
                "context_len": revision_context_len,
                "horizon_len": revision_horizon_len,
                "distance": distance,
            }
        )

    if not valid_revisions:
        raise ValueError(
            "Could not find valid TinyTimeMixer revisions in "
            f"model_path={model_path!r}."
        )

    valid_revisions = sorted(
        valid_revisions,
        key=lambda revision: revision["distance"],
    )
    selected_revision = valid_revisions[0]["name"]

    warn(
        "Selected TinyTimeMixer revision "
        f"{selected_revision!r} for model_path={model_path!r}, "
        f"context_len={context_len}, horizon_len={horizon_len}."
    )

    return selected_revision


def _groupby_instance_levels(data):
    levels = list(range(data.index.nlevels - 1))
    return levels[0] if len(levels) == 1 else levels


def _same_index(data):
    level = _groupby_instance_levels(data)
    grouped = data.groupby(level=level, sort=False)

    indexes = grouped.apply(lambda x: x.index.get_level_values(-1))
    max_length = max(len(idx) for idx in indexes)
    return indexes.iloc[0], max_length


def _frame2numpy(data):
    _, length = _same_index(data)
    level = _groupby_instance_levels(data)
    groups = data.groupby(level=level, sort=False)

    arr = []
    for _, frame in groups:
        values = np.expand_dims(frame.values.astype(np.float32), axis=0)
        padded, _ = _pad_truncate(values, length)
        arr.append(padded[0])

    return np.stack(arr, axis=0)


class PyTorchDataset(Dataset):
    """Dataset for use in sktime deep learning forecasters."""

    def __init__(
        self,
        y,
        context_length,
        prediction_length,
        X=None,
        frequency_token=None,
    ):
        """
        Initialize the dataset.

        Parameters
        ----------
        y : ndarray
            The time series data, shape (n_sequences, n_timestamps, n_dims)
        context_length : int
            The length of the past values
        prediction_length : int
            The length of the future values
        X : ndarray, optional (default=None)
            Exogenous variables, shape (n_sequences, n_timestamps, n_exog_dims)
            Should cover both past and future values for the entire time range.
            Then the columns of y and X must be named by the channels of the model.
        """
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.frequency_token = frequency_token

        # multi-index conversion for y
        if isinstance(y.index, pd.MultiIndex):
            self.y = _frame2numpy(y)
        else:
            self.y = np.expand_dims(y.values, axis=0)

        # Handle exogenous variables
        self.X = None
        if X is not None:
            self.channel_order = np.argsort([*y.columns, *X.columns])
            if isinstance(X.index, pd.MultiIndex):
                self.X = _frame2numpy(X)
            else:
                self.X = np.expand_dims(X.values, axis=0)

        self.n_sequences, self.n_timestamps, _ = self.y.shape
        self.single_length = max(
            1, (self.n_timestamps - self.context_length - self.prediction_length + 1)
        )

    def __len__(self):
        """Return the length of the dataset."""
        # Calculate the number of samples that can be created from each sequence
        return self.single_length * self.n_sequences

    def __getitem__(self, i):
        """Return data point."""
        from torch import tensor

        m = i % self.single_length
        n = i // self.single_length

        # Handle edge case where data is shorter than context + prediction length
        if self.n_timestamps < self.context_length + self.prediction_length:
            # Use all available data for past values and pad if necessary
            available_context = min(
                self.context_length, self.n_timestamps - self.prediction_length
            )
            available_context = max(1, available_context)

            past_values = self.y[n, :available_context, :]
            # Pad if context is shorter than required
            if past_values.shape[0] < self.context_length:
                padding_needed = self.context_length - past_values.shape[0]
                past_values = np.pad(
                    past_values,
                    ((padding_needed, 0), (0, 0)),
                    mode="constant",
                    constant_values=0,
                )

            # For future values, take the last available data points
            future_start = max(0, self.n_timestamps - self.prediction_length)
            future_values = self.y[
                n, future_start : future_start + self.prediction_length, :
            ]

            # Pad future values if needed
            if future_values.shape[0] < self.prediction_length:
                padding_needed = self.prediction_length - future_values.shape[0]
                future_values = np.pad(
                    future_values,
                    ((0, padding_needed), (0, 0)),
                    mode="constant",
                    constant_values=0,
                )
        else:
            past_values = self.y[n, m : m + self.context_length, :]
            future_values = self.y[
                n,
                m + self.context_length : m
                + self.context_length
                + self.prediction_length,
                :,
            ]

        observed_mask = np.ones_like(past_values)

        result = {
            "past_values": tensor(past_values).float(),
            "observed_mask": tensor(observed_mask).float(),
            "future_values": tensor(future_values).float(),
        }

        # Add exogenous variables if available
        if self.X is not None:
            if self.n_timestamps < self.context_length + self.prediction_length:
                # Handle short sequences for exogenous variables
                available_context = min(
                    self.context_length, self.n_timestamps - self.prediction_length
                )
                available_context = max(1, available_context)

                past_exog = self.X[n, :available_context, :]
                if past_exog.shape[0] < self.context_length:
                    padding_needed = self.context_length - past_exog.shape[0]
                    past_exog = np.pad(
                        past_exog,
                        ((padding_needed, 0), (0, 0)),
                        mode="constant",
                        constant_values=0,
                    )

                future_start = max(0, self.n_timestamps - self.prediction_length)
                future_exog = self.X[
                    n, future_start : future_start + self.prediction_length, :
                ]

                if future_exog.shape[0] < self.prediction_length:
                    padding_needed = self.prediction_length - future_exog.shape[0]
                    future_exog = np.pad(
                        future_exog,
                        ((0, padding_needed), (0, 0)),
                        mode="constant",
                        constant_values=0,
                    )
            else:
                # Normal case
                past_exog = self.X[n, m : m + self.context_length, :]
                future_exog = self.X[
                    n,
                    m + self.context_length : m
                    + self.context_length
                    + self.prediction_length,
                    :,
                ]

            past = np.hstack([past_values, past_exog])[:, self.channel_order]
            future = np.hstack([future_values, future_exog])[:, self.channel_order]
            past, future, _, _ = _scale_window(past, future)
            result["past_values"] = tensor(past).float()
            result["future_values"] = tensor(future).float()

        if self.frequency_token is not None:
            result["freq_token"] = tensor(self.frequency_token).int()

        return result


@_multiton
class _CachedTinyTimeMixer:
    """Cached TinyTimeMixer model, ensuring one instance per loading config."""

    def __init__(
        self,
        key,
        model_path,
        revision,
        device,
        user_config,
        use_source_package,
        fit_strategy,
    ):
        self.key = key
        self.model_path = model_path
        self.revision = revision
        self.device = device
        self.user_config = user_config
        self.use_source_package = use_source_package
        self.fit_strategy = fit_strategy
        self.model_ = None
        self._ttm_classes = None

    def load(self):
        """Load and return the cached model."""
        if self.model_ is not None:
            return self.model_

        config = self._build_config()
        self.model_, info = self._load_model(config)
        if self.device != "auto":
            self.model_ = self.model_.to(self.device)
        self._set_training_parameters(info)

        return self.model_

    def _set_training_parameters(self, info):
        """Set trainable parameters based on fit strategy."""
        mismatched_keys = info["mismatched_keys"]

        if self.fit_strategy == "full":
            self._set_requires_grad(True)
            return

        if self.fit_strategy == "minimal":
            self._set_requires_grad(False)
            if self.model_.config.exogenous_channel_indices is not None:
                # checkpoints without exogenous channels lack the weights to mix them
                weights = dict(self.model_.named_parameters()).keys()
                mismatched_keys = [*mismatched_keys, *(weights & info["missing_keys"])]
            for key in mismatched_keys:
                self._set_mismatched_key_trainable(key)
            return

        if self.fit_strategy == "zero-shot":
            if len(mismatched_keys) > 0:
                raise ValueError(
                    "fit_strategy='zero-shot' requires all pretrained weights to "
                    "match the loaded model configuration, but mismatched weights "
                    f"were found: {self._format_mismatched_keys(mismatched_keys)}. "
                    "Use fit_strategy='minimal' or 'full', or choose a compatible "
                    "model/configuration."
                )
            self._set_requires_grad(False)
            return

        raise ValueError(
            "Unknown fit_strategy. Expected one of 'zero-shot', 'minimal', "
            f"or 'full', but found {self.fit_strategy!r}."
        )

    def _set_requires_grad(self, requires_grad):
        """Set trainability for all model parameters."""
        for param in self.model_.parameters():
            param.requires_grad = requires_grad

    def _set_mismatched_key_trainable(self, key):
        """Set the module parameter corresponding to a mismatched key trainable."""
        # transformers>=5.0 may return tuples (key, shape) instead of plain strings.
        if isinstance(key, tuple):
            key = key[0]

        module = self.model_
        for attr_name in key.split(".")[:-1]:
            module = getattr(module, attr_name)

        parameter_name = key.split(".")[-1]
        getattr(module, parameter_name).requires_grad = True

    @staticmethod
    def _format_mismatched_keys(mismatched_keys):
        """Format mismatched key names for error messages."""
        formatted_keys = []
        for key in mismatched_keys:
            if isinstance(key, tuple):
                key = key[0]
            formatted_keys.append(str(key))
        return ", ".join(formatted_keys)

    def _load_model(self, config):
        """Load pretrained weights or initialize from config."""
        if self.model_path is not None:
            return self._load_from_pretrained(config)
        return self._load_from_config(config)

    def _load_from_pretrained(self, config):
        """Load TinyTimeMixer weights from ``self.model_path``."""
        TinyTimeMixerModel = self._get_model_class(config)

        return TinyTimeMixerModel.from_pretrained(
            self.model_path,
            revision=self.revision,
            config=config,
            output_loading_info=True,
            ignore_mismatched_sizes=True,
            device_map=self.device,
        )

    def _load_from_config(self, config):
        """Initialize TinyTimeMixer from config with random weights."""
        TinyTimeMixerModel = self._get_model_class(config)

        model = TinyTimeMixerModel(config=config)
        info = {"mismatched_keys": []}
        return model, info

    def _build_config(self):
        """Build the effective TinyTimeMixer config used for loading."""
        config = self._load_base_config()
        config_dict = config.to_dict()
        config_dict.update(self.user_config)
        return config.from_dict(config_dict)

    def _load_base_config(self):
        """Load pretrained config or create a default config for random init."""
        TinyTimeMixerConfig, _, _ = self._get_ttm_classes()

        if self.model_path is not None:
            return TinyTimeMixerConfig.from_pretrained(
                self.model_path,
                revision=self.revision,
            )

        if self.fit_strategy != "full":
            raise ValueError(
                "Invalid configuration: 'model_path' is set to None."
                "This requires 'fit_strategy' to be 'full'."
                "Please set 'fit_strategy' to 'full' or provide a valid model path."
            )

        config = TinyTimeMixerConfig()
        # call to initialize attributes like num_patchess
        config.check_and_init_preprocessing()
        return config

    def _get_model_class(self, config):
        """Return the TinyTimeMixer model class matching ``config``."""
        _, TinyTimeMixerForPrediction, TinyTimeMixerForDecomposedPrediction = (
            self._get_ttm_classes()
        )

        if self._is_decomposed_config(config):
            return TinyTimeMixerForDecomposedPrediction

        return TinyTimeMixerForPrediction

    @staticmethod
    def _is_decomposed_config(config):
        """Return whether ``config`` describes a decomposed TTM model."""
        return any(
            getattr(config, attr, None) is not None
            for attr in (
                "residual_context_length",
                "trend_patch_length",
                "trend_patch_stride",
                "trend_d_model",
                "trend_decoder_d_model",
                "trend_num_layers",
                "trend_decoder_num_layers",
                "trend_register_tokens",
                "trend_fft_length",
                "trend_multi_scale",
                "trend_adaptive_patching_levels",
                "trend_head_d_model",
            )
        )

    def _get_ttm_classes(self):
        """Return TinyTimeMixer config/model classes."""
        if self._ttm_classes is not None:
            return self._ttm_classes

        if self.use_source_package:
            from tsfm_public.models.tinytimemixer import (
                TinyTimeMixerConfig,
                TinyTimeMixerForDecomposedPrediction,
                TinyTimeMixerForPrediction,
            )
        else:
            from sktime.libs.granite_ttm import TinyTimeMixerConfig
            from sktime.libs.granite_ttm.modeling_tinytimemixer import (
                TinyTimeMixerForDecomposedPrediction,
                TinyTimeMixerForPrediction,
            )

        self._ttm_classes = (
            TinyTimeMixerConfig,
            TinyTimeMixerForPrediction,
            TinyTimeMixerForDecomposedPrediction,
        )
        return self._ttm_classes
