# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""TabICL-TS forecaster via reduction with ``tabicl.TabICLRegressor``."""

__author__ = ["aryamanDutta"]
__all__ = ["TabICLForecaster"]

from pathlib import Path

from sktime.forecasting.base._delegate import _DelegatedForecaster
from sktime.utils.singleton import _multiton


def _tabicl_checkpoint_cache_key(model_path, allow_auto_download, checkpoint_version):
    """Build deterministic key for immutable TabICL checkpoint loading state."""
    if model_path is None:
        model_path_str = None
    else:
        model_path_str = str(Path(model_path).expanduser().resolve())
        if Path(model_path_str).is_file():
            stat = Path(model_path_str).stat()
            model_path_str = (
                f"{model_path_str}|size={stat.st_size}|mtime_ns={stat.st_mtime_ns}"
            )
    key_dict = {
        "model_path": model_path_str,
        "allow_auto_download": bool(allow_auto_download),
        "checkpoint_version": str(checkpoint_version),
    }
    return str(sorted(key_dict.items()))


@_multiton
class _CachedTabICLCheckpoint:
    """Cache immutable TabICL checkpoint loading state."""

    def __init__(
        self,
        key,
        model_path,
        allow_auto_download,
        checkpoint_version,
    ):
        self.key = key
        self.model_path = model_path
        self.allow_auto_download = allow_auto_download
        self.checkpoint_version = checkpoint_version
        self._checkpoint = None
        self.model_path_ = None
        self.normalized_model_path = (
            Path(model_path).expanduser().resolve() if model_path is not None else None
        )

    def load(self):
        if self._checkpoint is not None:
            return self._checkpoint, self.model_path_

        import torch
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import LocalEntryNotFoundError

        repo_id = "jingang/TabICL"
        filename = self.checkpoint_version

        if self.model_path is None:
            try:
                model_path = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=filename,
                        local_files_only=True,
                    )
                )
            except LocalEntryNotFoundError:
                if not self.allow_auto_download:
                    raise ValueError(
                        f"Checkpoint '{filename}' not cached and automatic download "
                        "is disabled."
                    )
                model_path = Path(hf_hub_download(repo_id=repo_id, filename=filename))
            checkpoint = torch.load(
                model_path,
                map_location="cpu",
                weights_only=True,
            )
        else:
            model_path = self.normalized_model_path
            if model_path.exists():
                checkpoint = torch.load(
                    model_path,
                    map_location="cpu",
                    weights_only=True,
                )
            elif self.allow_auto_download:
                model_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    local_dir=model_path.parent,
                )
                downloaded_path = Path(cache_path)
                if downloaded_path != model_path:
                    downloaded_path.rename(model_path)
                checkpoint = torch.load(
                    model_path,
                    map_location="cpu",
                    weights_only=True,
                )
            else:
                raise ValueError(
                    f"Checkpoint not found at '{model_path}' and automatic download "
                    "is disabled."
                )

        if "config" not in checkpoint or "state_dict" not in checkpoint:
            raise AssertionError(
                "The checkpoint must contain 'config' and 'state_dict'."
            )

        self.model_path_ = model_path
        self._checkpoint = checkpoint
        return self._checkpoint, self.model_path_


class _CachedTabICLRegressorMixin:
    """Mixin adding immutable checkpoint loading state caching to TabICL."""

    def __init__(
        self,
        n_estimators=8,
        norm_methods=None,
        feat_shuffle_method="latin",
        outlier_threshold=4.0,
        batch_size=8,
        kv_cache=False,
        model_path=None,
        allow_auto_download=True,
        checkpoint_version="tabicl-regressor-v2-20260212.ckpt",
        device="cpu",
        use_amp="auto",
        use_fa3="auto",
        offload_mode="auto",
        disk_offload_dir=None,
        random_state=42,
        n_jobs=None,
        verbose=False,
        inference_config=None,
    ):
        super().__init__(
            n_estimators=n_estimators,
            norm_methods=norm_methods,
            feat_shuffle_method=feat_shuffle_method,
            outlier_threshold=outlier_threshold,
            batch_size=batch_size,
            kv_cache=kv_cache,
            model_path=model_path,
            allow_auto_download=allow_auto_download,
            checkpoint_version=checkpoint_version,
            device=device,
            use_amp=use_amp,
            use_fa3=use_fa3,
            offload_mode=offload_mode,
            disk_offload_dir=disk_offload_dir,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
            inference_config=inference_config,
        )

    def _load_model(self):
        """Load model architecture and weights from cached checkpoint state."""
        try:
            from tabicl import TabICL
        except ImportError:
            from tabicl._model.tabicl import TabICL

        key = _tabicl_checkpoint_cache_key(
            self.model_path,
            self.allow_auto_download,
            self.checkpoint_version,
        )
        cached = _CachedTabICLCheckpoint(
            key,
            model_path=self.model_path,
            allow_auto_download=self.allow_auto_download,
            checkpoint_version=self.checkpoint_version,
        )
        checkpoint, model_path = cached.load()

        self.model_path_ = model_path
        config = checkpoint["config"]
        self.model_config_ = config
        self.model_ = TabICL(**config)
        self.model_.load_state_dict(checkpoint["state_dict"])
        self.model_.eval()


def _get_cached_tabicl_regressor_class(TabICLRegressor):
    """Return a cached-checkpoint subclass of the installed TabICL regressor."""
    cached_class = globals().get("_CachedTabICLRegressor")
    if cached_class is not None and issubclass(cached_class, TabICLRegressor):
        return cached_class

    class CachedTabICLRegressor(_CachedTabICLRegressorMixin, TabICLRegressor):
        pass

    CachedTabICLRegressor.__name__ = "_CachedTabICLRegressor"
    CachedTabICLRegressor.__qualname__ = "_CachedTabICLRegressor"
    CachedTabICLRegressor.__module__ = __name__
    globals()["_CachedTabICLRegressor"] = CachedTabICLRegressor
    return CachedTabICLRegressor


def __getattr__(name):
    """Reconstruct the cached TabICL regressor class when unpickling."""
    if name == "_CachedTabICLRegressor":
        from tabicl import TabICLRegressor

        return _get_cached_tabicl_regressor_class(TabICLRegressor)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class TabICLForecaster(_DelegatedForecaster):
    """TabICL-TS foundation model forecaster via tabular reduction.

    Interfaces the official ``tabicl.TabICLRegressor`` estimator through
    ``sktime``'s :func:`~sktime.forecasting.compose.make_reduction` wrapper and
    ``_DelegatedForecaster``. TabICL (Tabular In-Context Learning) is a
    pretrained tabular foundation model that performs regression via
    in-context learning across training rows at inference time, without
    gradient-based fine-tuning.

    Reduction converts time-series forecasting into tabular regression by
    constructing lagged sliding-window feature matrices (and optional
    exogenous features) from the target series ``y``. ``TabICLRegressor`` is
    then conditioned on these training windows in context to forecast future
    steps.

    Supported reduction strategies via ``strategy``:

    - ``"recursive"`` (default): Fits a single one-step-ahead
      ``TabICLRegressor`` and feeds predictions back iteratively across the
      forecasting horizon. Does not require ``fh`` during ``fit``.
      Supports both local and global pooling.
    - ``"direct"``: Fits one ``TabICLRegressor`` per requested horizon step.
      Requires ``fh`` during ``fit`` and supports local pooling only.
    - ``"dirrec"``: Hybrid direct-recursive strategy fitting one estimator per
      horizon step with previous predicted horizons appended as features.
      Requires ``fh`` during ``fit``, supports local pooling only, and ignores
      exogenous ``X``.

    ``strategy="multioutput"`` is not supported because ``TabICLRegressor``
    only supports single-target regression.

    **Checkpoints (TabICLv2 default)**

    The default ``checkpoint_version="tabicl-regressor-v2-20260212.ckpt"``
    uses TabICLv2, which supports tabular regression. Published TabICLv1 and
    v1.1 checkpoints are classification-only and do not support regression.
    To select another TabICL regression checkpoint, pass ``checkpoint_version``
    (downloaded from Hugging Face Hub repo ``jingang/TabICL`` when
    ``model_path=None``) or supply a local checkpoint path via ``model_path``
    (with ``allow_auto_download`` controlling automatic Hub fallback).

    **Checkpoint license and access**

    The pretrained weights are licensed under the BSD 3-Clause License and
    are publicly available in the ``jingang/TabICL`` Hugging Face repository.
    No gated access or license acceptance parameter is required. Authoritative
    license and model information are available in the `TabICL model card
    <https://huggingface.co/jingang/TabICL>`_ and `TabICL LICENSE
    <https://github.com/soda-inria/tabicl/blob/main/LICENSE>`_.

    **KV Caching (``kv_cache``)**

    Setting ``kv_cache`` pre-computes training-context representations during
    ``fit`` to accelerate repeated ``predict`` calls (such as iterative steps
    in ``strategy="recursive"``), trading higher memory usage for faster
    inference:

    - ``False`` (default): No caching; re-encodes training windows on each
      ``predict`` call.
    - ``True`` or ``"kv"``: Caches key-value projections for both column
      embedding and ICL transformer layers. Fastest inference, highest memory
      footprint.
    - ``"repr"``: Caches column embedding KV projections and row-interaction
      representations (~24x less memory than ``"kv"`` for the ICL component)
      and re-runs the ICL transformer during ``predict``.

    **Installation**

    ``tabicl`` is an optional soft dependency and is not installed with core
    ``sktime``. Install it with ``pip install tabicl`` (version ``>=2.0.3``
    is required so ``kv_cache`` is accepted in the ``TabICLRegressor``
    constructor).

    Parameters
    ----------
    n_estimators : int, default=8
        Number of ensemble members used by ``TabICLRegressor``.
    norm_methods : str, list of str, or None, default=None
        Normalization methods applied across ensemble views: ``"none"``,
        ``"power"``, ``"quantile"``, ``"quantile_rtdl"``, or ``"robust"``.
        If ``None``, TabICL uses ``["none", "power"]``.
    feat_shuffle_method : {"none", "shift", "random", "latin"}, default="latin"
        Feature permutation strategy across ensemble members.
    outlier_threshold : float, default=4.0
        Z-score threshold for outlier detection and clipping.
    batch_size : int or None, default=8
        Number of ensemble members processed per batch during inference.
        If ``None``, all ensemble members are processed in a single batch.
    kv_cache : bool or {"kv", "repr"}, default=False
        Training-context caching mode built during ``fit``: ``False``,
        ``True`` / ``"kv"``, or ``"repr"``.
    model_path : str, pathlib.Path, or None, default=None
        Path to a local TabICL checkpoint file. If ``None``, downloads and
        caches ``checkpoint_version`` from Hugging Face Hub.
    allow_auto_download : bool, default=True
        Whether to download ``checkpoint_version`` automatically if not found
        locally.
    checkpoint_version : str, default="tabicl-regressor-v2-20260212.ckpt"
        Pretrained TabICL checkpoint filename to load or download when
        ``model_path`` is ``None`` or missing on disk.
    device : str, torch.device, or None, default="cpu"
        Torch device used for inference (e.g., ``"cpu"``, ``"cuda"``,
        ``"mps"``, ``"xpu"``). The default is deterministic CPU. Pass an
        accelerator explicitly to use it.
    use_amp : bool or "auto", default="auto"
        Whether to enable automatic mixed precision (AMP) during inference.
    use_fa3 : bool or "auto", default="auto"
        Whether to enable Flash Attention 3 on supported CUDA GPUs.
    offload_mode : {"auto", "gpu", "cpu", "disk"} or bool, default="auto"
        Memory offloading strategy for column-wise embeddings during
        inference.
    disk_offload_dir : str or None, default=None
        Directory for memory-mapped files when ``offload_mode="disk"`` or
        ``"auto"`` falls back to disk offloading.
    random_state : int or None, default=42
        Random seed controlling TabICL ensemble generation and feature
        shuffling.
    n_jobs : int or None, default=None
        Number of PyTorch CPU threads used during inference.
    verbose : bool, default=False
        Whether to print detailed inference logs from TabICL.
    inference_config : dict, tabicl.InferenceConfig, or None, default=None
        Fine-grained inference configuration passed to ``TabICLRegressor``.
        ``COL_CONFIG`` controls column-wise embedding, ``ROW_CONFIG`` controls
        row-wise interaction, and ``ICL_CONFIG`` controls dataset-wise
        in-context learning. Each section accepts inference-manager settings
        such as ``device``, ``use_amp``, ``use_fa3``, ``verbose``, batching,
        and offloading options. Unsupported top-level dictionary sections are
        ignored by TabICL. See the
        `TabICL inference API
        <https://tabicl.readthedocs.io/en/latest/api.html>`_.
    strategy : {"recursive", "direct", "dirrec"}, default="recursive"
        Reduction strategy passed to :func:`make_reduction`.
    window_length : int, default=10
        Length of the sliding window of past observations used as tabular
        features.
    pooling : {"local", "global"}, default="local"
        Pooling mode passed to :func:`make_reduction`. ``"local"`` fits
        separate models per series; ``"global"`` pools windows across
        panel/hierarchical series. Global pooling is supported only with
        ``strategy="recursive"``.
    windows_identical : bool, default=True
        Direct reduction only. Whether all horizon models use identical
        feature windows determined by the maximum horizon.

    Attributes
    ----------
    forecaster_ : BaseForecaster
        Fitted reduction forecaster returned by ``make_reduction`` wrapping
        ``tabicl.TabICLRegressor``.

    See Also
    --------
    sktime.forecasting.compose.make_reduction :
        Factory function used internally to reduce forecasting to regression.

    References
    ----------
    .. [1] Qu, Jingang, David Holzmüller, Marine Le Morvan, and Gaël
       Varoquaux (2026). "TabICLv2: A better, faster, scalable, and open
       tabular foundation model". https://arxiv.org/abs/2602.11139
    .. [2] TabICL repository: https://github.com/soda-inria/tabicl
    .. [3] TabICL API documentation:
       https://tabicl.readthedocs.io/en/latest/api.html

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.tabicl import TabICLForecaster  # doctest: +SKIP
    >>> y = load_airline()
    >>> forecaster = TabICLForecaster(  # doctest: +SKIP
    ...     window_length=12,
    ...     n_estimators=4,
    ...     kv_cache=True,
    ...     device="cpu",
    ... )
    >>> forecaster.fit(y, fh=[1, 2, 3])  # doctest: +SKIP
    TabICLForecaster(...)
    >>> y_pred = forecaster.predict()  # doctest: +SKIP
    """

    _delegate_name = "forecaster_"

    _tags = {
        # packaging info
        # --------------
        "authors": ["aryamanDutta"],
        "maintainers": ["aryamanDutta"],
        "python_dependencies": "tabicl>=2.0.3",
        # estimator type
        # --------------
        "category": ["foundation_model", "reduction"],
        "y_inner_mtype": "pd.Series",
        "X_inner_mtype": "pd.DataFrame",
        "capability:multivariate": False,
        "capability:exogenous": True,
        "capability:insample": False,
        "capability:missing_values": False,
        "capability:pred_int": False,
        "capability:update": True,
        "capability:random_state": True,
        "property:randomness": "derandomized",
        "requires-fh-in-fit": False,
        "X-y-must-have-same-index": True,
        # CI and test flags
        # -----------------
        "tests:vm": True,
        "tests:specific": ["sktime.forecasting.tests.test_tabicl"],
    }

    def __init__(
        self,
        n_estimators=8,
        norm_methods=None,
        feat_shuffle_method="latin",
        outlier_threshold=4.0,
        batch_size=8,
        kv_cache=False,
        model_path=None,
        allow_auto_download=True,
        checkpoint_version="tabicl-regressor-v2-20260212.ckpt",
        device="cpu",
        use_amp="auto",
        use_fa3="auto",
        offload_mode="auto",
        disk_offload_dir=None,
        random_state=42,
        n_jobs=None,
        verbose=False,
        inference_config=None,
        strategy="recursive",
        window_length=10,
        pooling="local",
        windows_identical=True,
    ):
        # TabICLRegressor parameters
        self.n_estimators = n_estimators
        self.norm_methods = norm_methods
        self.feat_shuffle_method = feat_shuffle_method
        self.outlier_threshold = outlier_threshold
        self.batch_size = batch_size
        self.kv_cache = kv_cache
        self.model_path = model_path
        self.allow_auto_download = allow_auto_download
        self.checkpoint_version = checkpoint_version
        self.device = device
        self.use_amp = use_amp
        self.use_fa3 = use_fa3
        self.offload_mode = offload_mode
        self.disk_offload_dir = disk_offload_dir
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.inference_config = inference_config

        # Reduction parameters
        self.strategy = strategy
        self.window_length = window_length
        self.pooling = pooling
        self.windows_identical = windows_identical

        super().__init__()

    def __dynamic_tags__(self):
        """Set tags conditioned on reduction ``strategy`` and ``pooling``."""
        if self.strategy in ("direct", "dirrec"):
            self.set_tags(**{"requires-fh-in-fit": True})
        else:
            self.set_tags(**{"requires-fh-in-fit": False})

        if self.strategy == "dirrec":
            self.set_tags(**{"capability:exogenous": False})
        else:
            self.set_tags(**{"capability:exogenous": True})

        if self.pooling == "global" and self.strategy == "recursive":
            global_mtypes = ["pd.DataFrame", "pd-multiindex", "pd_multiindex_hier"]
            self.set_tags(
                **{
                    "y_inner_mtype": global_mtypes,
                    "X_inner_mtype": global_mtypes,
                }
            )
        else:
            self.set_tags(
                **{
                    "y_inner_mtype": "pd.Series",
                    "X_inner_mtype": "pd.DataFrame",
                }
            )

    def _validate_reduction_params(self):
        """Validate reduction parameters before constructing the delegate."""
        valid_strategies = ("recursive", "direct", "dirrec")
        if self.strategy not in valid_strategies:
            if self.strategy == "multioutput":
                raise ValueError(
                    "strategy='multioutput' is not supported by TabICLForecaster "
                    "because TabICLRegressor only supports single-target regression. "
                    f"Use one of {valid_strategies}."
                )
            raise ValueError(
                f"Invalid `strategy`. `strategy` must be one of "
                f"{valid_strategies}, but found: {self.strategy!r}."
            )

        valid_pooling = ("local", "global")
        if self.pooling not in valid_pooling:
            raise ValueError(
                f"Invalid `pooling`. `pooling` must be one of "
                f"{valid_pooling}, but found: {self.pooling!r}."
            )

        if self.strategy == "dirrec" and self.pooling == "global":
            raise ValueError(
                "Invalid combination: `pooling='global'` is not supported with "
                "`strategy='dirrec'`. Use `pooling='local'` with `strategy='dirrec'`, "
                "or use `strategy='recursive'` with global pooling."
            )

        if self.strategy == "direct" and self.pooling == "global":
            raise ValueError(
                "Invalid combination: `strategy='direct'` with "
                "`pooling='global'` is not supported because global direct "
                "pooling does not generate horizon-specific target columns. Use "
                "`pooling='local'` for direct forecasting."
            )

    def _make_delegate(self):
        """Construct the reduction forecaster wrapping ``TabICLRegressor``."""
        self._validate_reduction_params()

        from tabicl import TabICLRegressor

        from sktime.forecasting.compose import make_reduction

        regressor_params = dict(
            n_estimators=self.n_estimators,
            norm_methods=self.norm_methods,
            feat_shuffle_method=self.feat_shuffle_method,
            outlier_threshold=self.outlier_threshold,
            batch_size=self.batch_size,
            kv_cache=self.kv_cache,
            model_path=self.model_path,
            allow_auto_download=self.allow_auto_download,
            checkpoint_version=self.checkpoint_version,
            device=self.device,
            use_amp=self.use_amp,
            use_fa3=self.use_fa3,
            offload_mode=self.offload_mode,
            disk_offload_dir=self.disk_offload_dir,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            inference_config=self.inference_config,
        )

        if getattr(TabICLRegressor, "__module__", "").startswith("tabicl"):
            cached_regressor_class = _get_cached_tabicl_regressor_class(TabICLRegressor)
            regressor = cached_regressor_class(**regressor_params)
        else:
            regressor = TabICLRegressor(**regressor_params)

        return make_reduction(
            estimator=regressor,
            strategy=self.strategy,
            window_length=self.window_length,
            scitype="tabular-regressor",
            pooling=self.pooling,
            windows_identical=self.windows_identical,
        )

    def _fit(self, y, X=None, fh=None):
        """Fit forecaster to training data.

        Parameters
        ----------
        y : pd.Series, pd.DataFrame, or multiindex panel/hierarchy
            Target time series to which to fit the forecaster.
        X : pd.DataFrame or multiindex panel/hierarchy, optional (default=None)
            Exogenous time series.
        fh : ForecastingHorizon or None, optional (default=None)
            Forecasting horizon with the steps ahead to predict.

        Returns
        -------
        self : reference to self
        """
        self.forecaster_ = self._make_delegate()
        self.forecaster_.fit(y=y, X=X, fh=fh)
        return self

    def fit(self, y, X=None, fh=None):
        """Fit and record whether exogenous variables were used."""
        result = super().fit(y=y, X=X, fh=fh)
        self._fit_with_exog_ = X is not None and self.get_tag("capability:exogenous")
        return result

    def update(self, y, X=None, update_params=True):
        """Update the forecaster, requiring X consistently with the fit call."""
        self.check_is_fitted()
        fit_with_exog = getattr(self, "_fit_with_exog_", False)

        if fit_with_exog and X is None:
            raise ValueError(
                "X must be provided when updating a TabICLForecaster fitted "
                "with exogenous variables."
            )
        return super().update(y=y, X=X, update_params=update_params)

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
        params : list of dict
            Parameters to create testing instances of the class.
        """
        params1 = {
            "n_estimators": 1,
            "batch_size": 1,
            "kv_cache": False,
            "device": "cpu",
            "strategy": "recursive",
            "window_length": 3,
        }
        params2 = {
            "n_estimators": 2,
            "batch_size": 2,
            "kv_cache": True,
            "device": "cpu",
            "strategy": "direct",
            "window_length": 3,
            "windows_identical": False,
        }
        return [params1, params2]
