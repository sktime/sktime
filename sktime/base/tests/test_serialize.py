# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for sktime serialization utilities."""

__author__ = ["geetu040"]

import json
import pickle
from copy import deepcopy
from io import BytesIO
from zipfile import ZipFile, is_zipfile

import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.base import BaseObject, load
from sktime.base._serialize import (
    FORMAT_VERSION,
    _KerasArtifactBackend,
    _LightningCheckpointArtifactBackend,
    _PretrainedArtifactBackend,
    _TorchStateDictArtifactBackend,
)
from sktime.forecasting.base import BaseForecaster
from sktime.forecasting.compose import TransformedTargetForecaster
from sktime.transformations.series.exponent import ExponentTransformer


# test fixtures
class _TestObject(BaseObject):
    """Simple object using standard pickle serialization."""

    def __init__(self, value=42):
        self.value = value
        super().__init__()


class _ObjectWithCache(BaseObject):
    """Object with a cache excluded from serialization."""

    _tags = {"serialization:skip": ("cache_",)}

    def __init__(self, value=42):
        self.value = value
        self.cache_ = lambda x: x
        super().__init__()


class _DummyPretrainedArtifact:
    """Dependency-free save_pretrained/from_pretrained test double."""

    def __init__(self, value):
        self.value = value

    def save_pretrained(self, path):
        """Save artifact data."""
        data = json.dumps({"value": self.value})
        (path / "model.json").write_text(data, encoding="utf-8")

    @classmethod
    def from_pretrained(cls, path):
        """Load artifact data."""
        data = (path / "model.json").read_text(encoding="utf-8")
        return cls(json.loads(data)["value"])


class _ObjectWithNativeArtifact(BaseObject):
    """Object with an attribute saved as a native artifact."""

    _tags = {"serialization:native_artifacts": ("model_",)}

    def __init__(self, value="fitted", include_artifact=True):
        self.value = value
        self.include_artifact = include_artifact
        self.model_ = _DummyPretrainedArtifact(value) if include_artifact else None
        super().__init__()


class _ObjectWithUnsupportedArtifact(BaseObject):
    """Object selecting an artifact with no serialization backend."""

    _tags = {"serialization:native_artifacts": ("artifact_",)}

    def __init__(self):
        self.artifact_ = object()
        super().__init__()


class _ObjectWithConflictingTags(BaseObject):
    """Object listing the same attribute in both serialization tags."""

    _tags = {
        "serialization:skip": ("model_",),
        "serialization:native_artifacts": ("model_",),
    }

    def __init__(self):
        self.model_ = "fitted"
        super().__init__()


class _ForecasterWithSkippedModel(BaseForecaster):
    """Forecaster with a model that cannot be pickled and is rebuilt on demand.

    The model is a generator, which neither pickle nor cloudpickle can serialize.
    """

    _tags = {
        "y_inner_mtype": "pd.Series",
        "capability:multivariate": False,
        "requires-fh-in-fit": False,
        "serialization:skip": ("model_",),
    }

    def _load_model(self):
        """Return the model, and build it if it is missing."""
        if not hasattr(self, "model_"):
            self.model_ = (x for x in ())
        return self.model_

    def _fit(self, y, X, fh):
        self._load_model()
        self.last_value_ = y.iloc[-1]
        self.name_ = y.name
        return self

    def _predict(self, fh, X):
        self._load_model()
        index = fh.to_absolute_index(self.cutoff)
        return pd.Series(self.last_value_, index=index, name=self.name_)


class _ForecasterWithOwnGetstate(_ForecasterWithSkippedModel):
    """Forecaster that defines its own ``__getstate__`` and sets the model to None."""

    def _load_model(self):
        """Return the model, and build it if it is None."""
        if getattr(self, "model_", None) is None:
            self.model_ = (x for x in ())
        return self.model_

    def __getstate__(self):
        """Return state with the model set to None."""
        return {**self.__dict__, "model_": None}


class _ObjectWithSkippedParameter(BaseObject):
    """Object whose skip tag lists a constructor parameter and an attribute."""

    _tags = {"serialization:skip": ("optimizer", "cache_")}

    def __init__(self, optimizer=None):
        self.optimizer = optimizer
        self.cache_ = "cache"
        super().__init__()


# test helpers
def _save_to_file(obj, tmp_path):
    """Save an object to a temporary zip file and return its path."""
    save_path = tmp_path / "object"
    archive = obj.save(save_path)
    archive.close()
    return save_path.with_suffix(".zip")


def _roundtrip(obj, storage, tmp_path):
    """Round-trip an object in memory or through a file."""
    serial = obj.save() if storage == "memory" else _save_to_file(obj, tmp_path)
    return load(serial)


def _load_archive(metadata, obj, storage, tmp_path):
    """Write a zip archive by hand, then load it in memory or from a file."""
    buffer = BytesIO()
    with ZipFile(buffer, "w") as file:
        file.writestr("_metadata", pickle.dumps(metadata))
        file.writestr("_obj", pickle.dumps(obj))

    if storage == "memory":
        return load((type(obj), buffer.getvalue()))
    zip_path = tmp_path / "archive.zip"
    zip_path.write_bytes(buffer.getvalue())
    return load(zip_path)


def _artifact_record(obj):
    """Return the class record stored in a native artifact index."""
    cls = type(obj)
    return {"class": f"{cls.__module__}.{cls.__qualname__}"}


def _assert_torch_state_equal(left, right):
    """Assert that two Torch modules contain the same state."""
    import torch

    left_state = left.state_dict()
    right_state = right.state_dict()

    assert left_state.keys() == right_state.keys()
    for key in left_state:
        assert torch.equal(left_state[key].cpu(), right_state[key].cpu())


@pytest.fixture
def dummy_pretrained_backend(monkeypatch):
    """Let generic native-artifact tests use their dependency-free test double."""
    original_supports = _PretrainedArtifactBackend.supports

    def supports(self, obj):
        if isinstance(obj, _DummyPretrainedArtifact):
            return True
        return original_supports(self, obj)

    monkeypatch.setattr(_PretrainedArtifactBackend, "supports", supports)


# standard serialization tests
@pytest.mark.parametrize("serialization_format", ["pickle", "cloudpickle"])
def test_standard_serialization_in_memory(serialization_format):
    """Objects without serialization tags use the existing pickle container."""
    if serialization_format == "cloudpickle":
        pytest.importorskip("cloudpickle")

    obj = _TestObject(value="saved")
    cls, serial = obj.save(serialization_format=serialization_format)

    assert cls is _TestObject
    assert not is_zipfile(BytesIO(serial))
    assert load((cls, serial)).value == "saved"


def test_standard_serialization_to_file(tmp_path):
    """Standard file saves contain only metadata and the pickled object."""
    obj = _TestObject(value="saved")
    zip_path = _save_to_file(obj, tmp_path)

    with ZipFile(zip_path) as file:
        assert set(file.namelist()) == {"_metadata", "_obj"}

    assert load(zip_path).value == "saved"


def test_metadata_is_versioned_dict(tmp_path):
    """File saves store the format version, class and format in _metadata."""
    zip_path = _save_to_file(_TestObject(), tmp_path)

    with ZipFile(zip_path) as file:
        metadata = pickle.loads(file.read("_metadata"))

    assert metadata == {
        "format_version": FORMAT_VERSION,
        "class": _TestObject,
        "serialization_format": "pickle",
    }


@pytest.mark.parametrize("serialization_format", ["pickle", "cloudpickle"])
def test_registered_format_roundtrip_to_file(serialization_format, tmp_path):
    """Each registered format round-trips through a file and is recorded."""
    if serialization_format == "cloudpickle":
        pytest.importorskip("cloudpickle")

    obj = _TestObject(value="saved")
    save_path = tmp_path / "object"
    obj.save(save_path, serialization_format=serialization_format).close()
    zip_path = save_path.with_suffix(".zip")

    with ZipFile(zip_path) as file:
        metadata = pickle.loads(file.read("_metadata"))

    assert obj._get_serializer(serialization_format).__name__ == serialization_format
    assert metadata["serialization_format"] == serialization_format
    assert load(zip_path).value == "saved"


@pytest.mark.parametrize("storage", ["memory", "file"])
def test_bare_class_metadata_still_loads(storage, tmp_path):
    """Older archives storing only the class in _metadata still load."""
    loaded = _load_archive(_TestObject, _TestObject(value="old"), storage, tmp_path)

    assert loaded.value == "old"


# serialization tag tests
@pytest.mark.parametrize("storage", ["memory", "file"])
def test_skipped_attribute_is_not_serialized(storage, tmp_path):
    """Skipped attributes are omitted without changing the original object."""
    obj = _ObjectWithCache()
    original_cache = obj.cache_

    loaded = _roundtrip(obj, storage, tmp_path)

    assert not hasattr(loaded, "cache_")
    assert obj.cache_ is original_cache


@pytest.mark.parametrize("storage", ["memory", "file"])
def test_native_artifact_roundtrip(storage, tmp_path, dummy_pretrained_backend):
    """Native artifacts round-trip in memory and through a file."""
    obj = _ObjectWithNativeArtifact(value="model weights")
    original_model = obj.model_

    loaded = _roundtrip(obj, storage, tmp_path)

    assert loaded.model_.value == "model weights"
    assert obj.model_ is original_model


def test_native_artifact_archive_layout(tmp_path, dummy_pretrained_backend):
    """Native artifacts are stored under _artifacts with an index."""
    zip_path = _save_to_file(_ObjectWithNativeArtifact(), tmp_path)

    with ZipFile(zip_path) as file:
        files = {name for name in file.namelist() if not name.endswith("/")}
        index = json.loads(file.read("_artifacts/index.json"))
        stored_obj = pickle.loads(file.read("_obj"))

    assert files == {
        "_metadata",
        "_obj",
        "_artifacts/index.json",
        "_artifacts/model_/model.json",
    }
    assert index["model_"]["backend"] == "pretrained"
    assert index["model_"]["path"] == "model_"
    assert not hasattr(stored_obj, "model_")


def test_none_native_artifact_is_omitted(tmp_path):
    """A native artifact set to None does not create an _artifacts directory."""
    obj = _ObjectWithNativeArtifact(include_artifact=False)
    zip_path = _save_to_file(obj, tmp_path)

    with ZipFile(zip_path) as file:
        assert set(file.namelist()) == {"_metadata", "_obj"}

    loaded = load(zip_path)
    assert not hasattr(loaded, "model_")


def test_unsupported_artifact_raises_and_restores_object(tmp_path):
    """An unsupported artifact gives a clear error and remains on the source."""
    obj = _ObjectWithUnsupportedArtifact()
    original_artifact = obj.artifact_

    with pytest.raises(TypeError, match="No native serialization backend"):
        obj.save(tmp_path / "object")

    assert obj.artifact_ is original_artifact


@pytest.mark.parametrize("storage", ["memory", "file"])
def test_attribute_in_both_tags_raises(storage, tmp_path):
    """An attribute listed in both serialization tags gives a clear error."""
    obj = _ObjectWithConflictingTags()

    with pytest.raises(ValueError, match="tagged both"):
        _roundtrip(obj, storage, tmp_path)

    assert obj.model_ == "fitted"


# nested objects, plain pickle and deepcopy
NESTED_FORECASTERS = [_ForecasterWithSkippedModel, _ForecasterWithOwnGetstate]


def _y_univariate():
    """Return a small series."""
    return pd.Series([1.0, 2.0, 3.0, 4.0], name="a")


def _y_two_columns():
    """Return a small data frame with two columns."""
    return pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [4.0, 3.0, 2.0, 1.0]})


@pytest.mark.parametrize("forecaster_class", NESTED_FORECASTERS)
@pytest.mark.parametrize("storage", ["memory", "file"])
def test_skipped_attribute_in_pipeline(storage, forecaster_class, tmp_path):
    """A forecaster with a skipped model can be saved inside a pipeline."""
    pipe = TransformedTargetForecaster(
        [("transform", ExponentTransformer()), ("forecast", forecaster_class())]
    )
    pipe.fit(_y_univariate(), fh=[1, 2])
    expected = pipe.predict()

    loaded = _roundtrip(pipe, storage, tmp_path)

    inner = loaded.steps_[-1][1]
    assert getattr(inner, "model_", None) is None
    pd.testing.assert_series_equal(loaded.predict(), expected)
    # the original keeps its model
    assert pipe.steps_[-1][1].model_ is not None


@pytest.mark.parametrize("forecaster_class", NESTED_FORECASTERS)
@pytest.mark.parametrize("storage", ["memory", "file"])
def test_skipped_attribute_multivariate_y(storage, forecaster_class, tmp_path):
    """Column copies of a forecaster with a skipped model can be saved."""
    forecaster = forecaster_class().fit(_y_two_columns(), fh=[1, 2])
    expected = forecaster.predict()
    assert forecaster.forecasters_.shape == (1, 2)

    loaded = _roundtrip(forecaster, storage, tmp_path)

    for inner in loaded.forecasters_.iloc[0]:
        assert getattr(inner, "model_", None) is None
    pd.testing.assert_frame_equal(loaded.predict(), expected)


@pytest.mark.parametrize("forecaster_class", NESTED_FORECASTERS)
@pytest.mark.parametrize(
    "copy_function",
    [lambda x: pickle.loads(pickle.dumps(x)), deepcopy],
    ids=["pickle", "deepcopy"],
)
def test_skipped_attribute_plain_pickle_and_deepcopy(copy_function, forecaster_class):
    """Skipped attributes are left out by plain pickle and by deepcopy."""
    forecaster = forecaster_class().fit(_y_univariate(), fh=[1, 2])
    expected = forecaster.predict()
    model = forecaster.model_

    copied = copy_function(forecaster)

    assert getattr(copied, "model_", None) is None
    pd.testing.assert_series_equal(copied.predict(), expected)
    assert forecaster.model_ is model


def test_skipped_constructor_parameter_is_kept_by_pickle():
    """Plain pickle keeps constructor parameters, also if they are tagged as skip."""
    obj = _ObjectWithSkippedParameter(optimizer="adam")

    loaded = pickle.loads(pickle.dumps(obj))

    assert loaded.get_params() == {"optimizer": "adam"}
    assert loaded.clone().optimizer == "adam"
    assert not hasattr(loaded, "cache_")


@pytest.mark.parametrize("storage", ["memory", "file"])
def test_skipped_constructor_parameter_is_kept_by_save(storage, tmp_path):
    """save keeps constructor parameters, also if they are tagged as skip."""
    obj = _ObjectWithSkippedParameter(optimizer="adam")

    loaded = _roundtrip(obj, storage, tmp_path)

    assert loaded.get_params() == {"optimizer": "adam"}
    assert not hasattr(loaded, "cache_")
    assert obj.optimizer == "adam"
    assert obj.cache_ == "cache"


def test_native_artifact_is_kept_by_pickle():
    """Plain pickle and deepcopy keep native artifacts, only save moves them."""
    obj = _ObjectWithNativeArtifact(value="model weights")

    assert pickle.loads(pickle.dumps(obj)).model_.value == "model weights"
    assert deepcopy(obj).model_.value == "model weights"


# input validation tests
@pytest.mark.parametrize("serialization_format", [None, "json", "joblib"])
def test_invalid_serialization_format_raises(serialization_format):
    """Unsupported serialization formats raise a ValueError."""
    with pytest.raises(ValueError, match="not yet supported"):
        _TestObject().save(serialization_format=serialization_format)


def test_invalid_save_path_raises():
    """The save path must be a string, pathlib Path, or None."""
    with pytest.raises(TypeError, match="string or a Path object"):
        _TestObject().save(42)


def test_invalid_memory_container_raises():
    """An in-memory serialization container must have exactly two items."""
    with pytest.raises(ValueError, match="tuple of size 2"):
        load((_TestObject, b"data", b"extra"))


def test_invalid_load_type_raises():
    """Load rejects unsupported input types."""
    with pytest.raises(TypeError, match="serial must either"):
        load(42)


@pytest.mark.parametrize("storage", ["memory", "file"])
def test_future_format_version_raises(storage, tmp_path):
    """Archives from a newer serialization format version are rejected."""
    metadata = {
        "format_version": FORMAT_VERSION + 1,
        "class": _TestObject,
        "serialization_format": "pickle",
    }

    with pytest.raises(ValueError, match="supports at most"):
        _load_archive(metadata, _TestObject(), storage, tmp_path)


@pytest.mark.parametrize("storage", ["memory", "file"])
def test_old_archive_with_native_artifacts_raises(storage, tmp_path):
    """Archives from before format version 2 are refused if the class has artifacts.

    Older sktime versions saved these objects with code that has been removed.
    """
    obj = _ObjectWithNativeArtifact(value="old")

    with pytest.raises(ValueError, match="older version of sktime"):
        _load_archive(_ObjectWithNativeArtifact, obj, storage, tmp_path)


@pytest.mark.parametrize("old_format", ["pickle", "tensorflow"])
def test_old_in_memory_save_with_native_artifacts_raises(old_format):
    """Old in-memory saves of a class with native artifacts are refused.

    Saves of such classes are now always zip archives. Older sktime versions
    pickled them directly, or used a tuple of 3 items for TensorFlow estimators.
    """
    if old_format == "pickle":
        stored = pickle.dumps(_ObjectWithNativeArtifact(value="old"))
    else:
        stored = (b"estimator", b"keras model", b"history")

    with pytest.raises(ValueError, match="older version of sktime"):
        load((_ObjectWithNativeArtifact, stored))


@pytest.mark.parametrize("storage", ["memory", "file"])
def test_instance_with_native_artifacts_off_still_loads(storage, tmp_path):
    """An instance that turns off the native artifacts of its class still loads."""
    obj = _ObjectWithNativeArtifact(include_artifact=False)
    obj.set_tags(**{"serialization:native_artifacts": ()})

    loaded = _roundtrip(obj, storage, tmp_path)

    assert loaded.get_params() == obj.get_params()
    assert loaded.model_ is None


# native artifact backend tests
PRETRAINED_AVAILABLE = _check_soft_dependencies(
    ["transformers", "torch"], severity="none"
)
PEFT_AVAILABLE = _check_soft_dependencies(
    ["peft", "transformers", "torch"], severity="none"
)
KERAS_AVAILABLE = _check_soft_dependencies("tensorflow", severity="none")
LIGHTNING_AVAILABLE = _check_soft_dependencies(["lightning", "torch"], severity="none")
TORCH_AVAILABLE = _check_soft_dependencies("torch", severity="none")


@pytest.mark.skipif(not PRETRAINED_AVAILABLE, reason="requires transformers and torch")
def test_pretrained_artifact_backend(tmp_path):
    """Pretrained models are saved and loaded with their native API."""
    from transformers import BertConfig, BertModel

    config = BertConfig(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        vocab_size=32,
    )
    model = BertModel(config)
    backend = _PretrainedArtifactBackend()
    path = tmp_path / "pretrained"
    path.mkdir()

    assert backend.supports(model)
    backend.save(model, path, estimator=None, name="model")
    loaded = backend.load(
        path,
        _artifact_record(model),
        estimator=None,
        name="model",
    )

    assert (path / "config.json").exists()
    _assert_torch_state_equal(model, loaded)


@pytest.mark.skipif(not PEFT_AVAILABLE, reason="requires peft, transformers and torch")
def test_pretrained_artifact_backend_peft(tmp_path, monkeypatch):
    """PEFT adapters retain their special base-model loading path."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import BertConfig, BertModel

    config = BertConfig(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        vocab_size=32,
    )
    model = get_peft_model(
        BertModel(config),
        LoraConfig(target_modules=["query", "value"]),
    )

    class _ArtifactFactory:
        @staticmethod
        def _get_native_artifact_load_kwargs(name):
            return {"model": BertModel(config)}

    backend = _PretrainedArtifactBackend()
    path = tmp_path / "peft"
    path.mkdir()

    assert backend.supports(model)
    backend.save(model, path, estimator=None, name="model")
    monkeypatch.setattr(backend, "_load_class", lambda record: type(model))
    loaded = backend.load(
        path,
        {},
        estimator=_ArtifactFactory(),
        name="model",
    )

    expected = {k: v for k, v in model.state_dict().items() if "lora_" in k}
    actual = {k: v for k, v in loaded.state_dict().items() if "lora_" in k}
    assert expected.keys() == actual.keys()
    assert all(torch.equal(expected[k], actual[k]) for k in expected)


@pytest.mark.skipif(not KERAS_AVAILABLE, reason="requires tensorflow")
def test_keras_artifact_backend(tmp_path):
    """Keras models are saved and loaded as .keras files."""
    import numpy as np
    from tensorflow import keras

    model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(1)])
    model(np.zeros((1, 2)))
    backend = _KerasArtifactBackend()
    estimator = _TestObject()
    path = tmp_path / "keras"
    path.mkdir()

    assert backend.supports(model)
    backend.save(model, path, estimator=estimator, name="model")
    loaded = backend.load(
        path,
        _artifact_record(model),
        estimator=estimator,
        name="model",
    )

    assert (path / "model.keras").exists()
    for expected, actual in zip(model.get_weights(), loaded.get_weights()):
        np.testing.assert_array_equal(expected, actual)


@pytest.mark.skipif(not KERAS_AVAILABLE, reason="requires tensorflow")
@pytest.mark.parametrize("storage", ["memory", "file"])
@pytest.mark.parametrize("fitted", [False, True], ids=["unfitted", "fitted"])
@pytest.mark.parametrize("optimizer", [None, "object"])
@pytest.mark.parametrize("scitype", ["classifier", "regressor"])
def test_tensorflow_optimizer_parameter_after_load(
    scitype, optimizer, fitted, storage, tmp_path
):
    """The optimizer parameter of TensorFlow estimators is kept by save and load."""
    import numpy as np
    from tensorflow import keras

    from sktime.classification.deep_learning import CNNClassifier
    from sktime.regression.deep_learning import CNNRegressor

    if optimizer == "object":
        optimizer = keras.optimizers.Adamax(learning_rate=0.005)
    cls = CNNClassifier if scitype == "classifier" else CNNRegressor
    estimator = cls(n_epochs=1, optimizer=optimizer, random_state=0)
    X = np.random.default_rng(0).normal(size=(8, 2, 12))
    if fitted:
        y = np.array(["a", "b"] * 4) if scitype == "classifier" else np.arange(8.0)
        estimator.fit(X, y)

    loaded = _roundtrip(estimator, storage, tmp_path)

    params = estimator.get_params()
    loaded_params = loaded.get_params()
    loaded_optimizer = loaded_params.pop("optimizer")
    original_optimizer = params.pop("optimizer")
    assert original_optimizer is optimizer
    assert loaded_params == params
    if optimizer is None:
        assert loaded_optimizer is None
    else:
        assert type(loaded_optimizer) is type(optimizer)
        assert loaded_optimizer.get_config() == optimizer.get_config()

    assert loaded.is_fitted == fitted
    if fitted:
        assert loaded.optimizer_ is loaded.model_.optimizer
        if scitype == "classifier":
            expected, actual = estimator.predict_proba(X), loaded.predict_proba(X)
        else:
            expected, actual = estimator.predict(X), loaded.predict(X)
        np.testing.assert_allclose(actual, expected)


@pytest.mark.skipif(not KERAS_AVAILABLE, reason="requires tensorflow")
@pytest.mark.parametrize("copy_method", ["pickle", "deepcopy"])
def test_tensorflow_optimizer_parameter_is_copied_by_config(copy_method):
    """A Keras optimizer parameter is pickled by its config, as Keras 2 needs."""
    from tensorflow import keras

    from sktime.base._serialize import _KerasOptimizerConfig
    from sktime.classification.deep_learning import CNNClassifier

    optimizer = keras.optimizers.Adamax(learning_rate=0.005)
    estimator = CNNClassifier(optimizer=optimizer)
    assert isinstance(estimator.__getstate__()["optimizer"], _KerasOptimizerConfig)

    if copy_method == "pickle":
        copied = pickle.loads(pickle.dumps(estimator))
    else:
        copied = deepcopy(estimator)

    assert estimator.optimizer is optimizer
    assert copied.optimizer is not optimizer
    assert type(copied.optimizer) is type(optimizer)
    assert copied.optimizer.get_config() == optimizer.get_config()


@pytest.mark.skipif(not LIGHTNING_AVAILABLE, reason="requires lightning and torch")
def test_lightning_artifact_backend(tmp_path):
    """Lightning modules are saved and loaded from checkpoints."""
    from lightning.pytorch.demos.boring_classes import BoringModel

    model = BoringModel()
    backend = _LightningCheckpointArtifactBackend()
    path = tmp_path / "lightning"
    path.mkdir()

    assert backend.supports(model)
    backend.save(model, path, estimator=None, name="model")
    loaded = backend.load(
        path,
        _artifact_record(model),
        estimator=None,
        name="model",
    )

    assert (path / "model.ckpt").exists()
    _assert_torch_state_equal(model, loaded)


@pytest.mark.skipif(not LIGHTNING_AVAILABLE, reason="requires lightning and torch")
def test_lightning_artifact_backend_object_hparams(tmp_path):
    """Lightning checkpoints load when hyperparameters hold non-data objects."""
    from functools import partial

    from lightning.pytorch.demos.boring_classes import BoringModel

    model = BoringModel()
    model.save_hyperparameters({"activation": partial(max, 0)})
    backend = _LightningCheckpointArtifactBackend()
    path = tmp_path / "lightning"
    path.mkdir()

    backend.save(model, path, estimator=None, name="model")
    loaded = backend.load(
        path,
        _artifact_record(model),
        estimator=None,
        name="model",
    )

    _assert_torch_state_equal(model, loaded)


@pytest.mark.skipif(not LIGHTNING_AVAILABLE, reason="requires lightning and torch")
def test_lightning_artifact_backend_without_weights_only_argument(
    tmp_path, monkeypatch
):
    """Checkpoints also load with Lightning<2.6, which has no ``weights_only``."""
    from functools import partial

    from lightning.pytorch.demos.boring_classes import BoringModel

    def load_from_checkpoint(cls, checkpoint_path, map_location=None, **kwargs):
        raise AssertionError("Lightning<2.4 would load with the torch default")

    monkeypatch.setattr(
        BoringModel, "load_from_checkpoint", classmethod(load_from_checkpoint)
    )

    model = BoringModel()
    model.save_hyperparameters({"activation": partial(max, 0)})
    backend = _LightningCheckpointArtifactBackend()
    path = tmp_path / "lightning"
    path.mkdir()

    backend.save(model, path, estimator=None, name="model")
    loaded = backend.load(
        path,
        _artifact_record(model),
        estimator=None,
        name="model",
    )

    assert type(loaded) is BoringModel
    _assert_torch_state_equal(model, loaded)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
def test_torch_state_dict_artifact_backend(tmp_path):
    """Torch modules are rebuilt and loaded from CPU state dictionaries."""
    import torch

    class _ArtifactFactory:
        @staticmethod
        def _create_torch_artifact(name):
            assert name == "network"
            return torch.nn.Linear(2, 1)

    model = torch.nn.Linear(2, 1)
    backend = _TorchStateDictArtifactBackend()
    estimator = _ArtifactFactory()
    path = tmp_path / "torch"
    path.mkdir()

    assert backend.supports(model)
    backend.save(model, path, estimator=estimator, name="network")
    loaded = backend.load(
        path,
        _artifact_record(model),
        estimator=estimator,
        name="network",
    )

    assert (path / "state_dict.pt").exists()
    _assert_torch_state_equal(model, loaded)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
def test_torch_forecaster_pretrain_after_load():
    """A second pretrain after load trains the loaded network, as without saving."""
    import torch

    from sktime.forecasting.ltsf import LTSFLinearForecaster
    from sktime.utils._testing.hierarchical import _make_hierarchical

    y = _make_hierarchical(
        hierarchy_levels=(3,), min_timepoints=30, max_timepoints=30, random_state=0
    )
    forecaster = LTSFLinearForecaster(seq_len=8, pred_len=3, num_epochs=2, lr=0.05)
    forecaster.pretrain(y)

    loaded = load(forecaster.save())
    not_saved = deepcopy(forecaster)
    for estimator in (loaded, not_saved):
        torch.manual_seed(0)
        estimator.pretrain(y)

    params = zip(
        forecaster.network.parameters(),
        loaded.network.parameters(),
        not_saved.network.parameters(),
    )
    for before, after_load, after_no_save in params:
        assert not torch.equal(before, after_load)
        assert torch.equal(after_load, after_no_save)
