"""Saturn embeddings for multivariate time series."""

from numbers import Integral

import numpy as np
import pandas as pd

from sktime.transformations.base import BaseTransformer
from sktime.utils.singleton import _multiton


@_multiton
class _CachedSaturn:
    """Saturn encoder, loaded once per model and device and shared by estimators."""

    def __init__(self, key, model_name, device):
        self.key = key
        self.model_name = model_name
        self.device = device
        self._model = None

    def load(self):
        """Return the encoder, loading it on the first call."""
        if self._model is None:
            from sktime.libs.saturn import load_pretrained

            self._model = load_pretrained(self.model_name, device=self.device)
        return self._model


def _load_model(model_name, device):
    key = str(sorted({"model_name": str(model_name), "device": str(device)}.items()))
    return _CachedSaturn(key, model_name, device).load()


def _window(frame, mode):
    import torch
    from torch.nn import functional as F

    values = frame.to_numpy(dtype=np.float32)
    length = len(values)
    if length == 512 or (length > 512 and mode == "last"):
        return values[-512:]
    channels = torch.from_numpy(values.T.copy()).double().unsqueeze(0)
    if length > 512 and mode == "block_average":
        resized = F.adaptive_avg_pool1d(channels, 512)
    else:
        resized = F.interpolate(channels, size=512, mode="linear", align_corners=False)
    return resized.squeeze(0).T.float().numpy()


class SaturnTransformer(BaseTransformer):
    """Embed each series using a frozen Saturn encoder from Forgis Labs [1]_.

    Parameters
    ----------
    model_name : str or pathlib.Path, default="saturn-10m"
        Released preset (saturn-1m, saturn-10m, saturn-20m), Hugging Face
        repository ID, or directory containing config.json and model.safetensors.
        Remote checkpoints use the Hugging Face cache.
    pool : {"attn", "mean", "middle"}, default="attn"
        Attention pooling or mean pooling returns one vector per series.
        Middle-block pooling returns one vector per channel, flattened in order.
    length_handling : {"last", "block_average", "stretch"}, default="last"
        For series longer than 512 steps, keep the last 512 samples, average
        blocks, or interpolate linearly, respectively. Shorter series are always
        stretched by linear interpolation. Each window has 512 time steps.
    batch_size : int, default=32
        Maximum number of series per forward pass.
    device : str, default="cpu"
        PyTorch device, for example "cpu" or "cuda".
    license_accepted : bool, default=False
        Set to True to accept the CC BY-NC-SA 4.0 license for the Saturn
        encoder and weights before loading a model.

    References
    ----------
    .. [1] Forgis Labs, Saturn. https://github.com/Forgis-Labs/Saturn

    Examples
    --------
    >>> from sktime.transformations.saturn import SaturnTransformer
    >>> from sklearn.linear_model import LogisticRegression
    >>> encoder = SaturnTransformer(license_accepted=True)  # doctest: +SKIP
    >>> clf = encoder * LogisticRegression()  # doctest: +SKIP
    """

    _tags = {
        "authors": ["piyushraj44"],
        "category": ["deep_learning", "foundation_model"],
        "python_dependencies": [
            "torch>=2.1",
            "safetensors>=0.4",
            "huggingface_hub>=0.34",
        ],
        "tests:vm": True,
        "tests:libs": ["sktime.libs.saturn"],
        "tests:specific": ["sktime.transformations.tests.test_saturn"],
        "X_inner_mtype": "pd-multiindex",
        "scitype:transform-input": "Series",
        "scitype:transform-output": "Primitives",
        "capability:multivariate": True,
        "capability:unequal_length": True,
        "capability:unequal_length:removes": True,
        "capability:missing_values": False,
        "fit_is_empty": True,
    }

    def __init__(
        self,
        model_name="saturn-10m",
        pool="attn",
        length_handling="last",
        batch_size=32,
        device="cpu",
        license_accepted=False,
    ):
        self.model_name = model_name
        self.pool = pool
        self.length_handling = length_handling
        self.batch_size = batch_size
        self.device = device
        self.license_accepted = license_accepted
        super().__init__()

    def __post_init__(self):
        """Validate parameters."""
        if self.pool not in ("attn", "mean", "middle"):
            raise ValueError("pool must be 'attn', 'mean', or 'middle'.")
        if self.length_handling not in ("last", "block_average", "stretch"):
            raise ValueError(
                "length_handling must be 'last', 'block_average', or 'stretch'."
            )
        if not isinstance(self.batch_size, Integral) or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")

    def _transform(self, X, y=None):
        if self.license_accepted is not True:
            raise ValueError("Saturn requires license_accepted=True (CC BY-NC-SA 4.0).")

        from sktime.libs.saturn import embed

        model = _load_model(self.model_name, self.device)
        # factorize numbers instances in the order they first appear, which
        # groupby(sort=False) does not guarantee for ordered categorical levels
        # on pandas 1.5
        level = X.index.get_level_values(0)
        codes, instances = pd.factorize(level, use_na_sentinel=False)
        order = np.argsort(codes, kind="stable")
        splits = np.cumsum(np.bincount(codes))[:-1]
        frames = [X.iloc[rows] for rows in np.split(order, splits)]
        result = []
        for start in range(0, len(frames), self.batch_size):
            batch = frames[start : start + self.batch_size]
            windows = np.stack(
                [_window(frame, self.length_handling) for frame in batch]
            )
            z = embed(model, windows, pool=self.pool, batch_size=self.batch_size)
            result.append(z.reshape(len(batch), -1).numpy())
        return pd.DataFrame(np.concatenate(result), index=list(instances))

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return small CPU configurations for estimator checks."""
        return [
            {"model_name": "saturn-1m", "license_accepted": True},
            {"model_name": "saturn-1m", "pool": "middle", "license_accepted": True},
        ]
