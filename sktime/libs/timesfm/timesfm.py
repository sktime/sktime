# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""TimesFM forecast API for inference."""

import collections
import dataclasses
import logging
import multiprocessing
import time
from collections.abc import Sequence
from os import path
from typing import Any, Literal

from sktime.utils.dependencies import _safe_import

es = _safe_import("einshape")
jax = _safe_import("jax")
jnp = _safe_import("jax.numpy")

snapshot_download = _safe_import("huggingface_hub.snapshot_download")

CheckpointType = _safe_import("paxml.checkpoints.CheckpointType")
restore_checkpoint = _safe_import("paxml.checkpoints.restore_checkpoint")
create_state_partition_specs = _safe_import(
    "paxml.tasks_lib.create_state_partition_specs"
)
create_state = _safe_import("paxml.tasks_lib.create_state")
create_state_unpadded_shapes = _safe_import(
    "paxml.tasks_lib.create_state_unpadded_shapes"
)

FLAX = CheckpointType.FLAX

instantiate = _safe_import("praxis.base_hyperparams.instantiate")
JaxContext = _safe_import("praxis.base_layer.JaxContext")
PARAMS = _safe_import("praxis.base_layer.PARAMS")
RANDOM = _safe_import("praxis.base_layer.RANDOM")
Config = _safe_import("praxis.pax_fiddle.Config")
NestedMap = _safe_import("praxis.py_utils.NestedMap")
JTensor = _safe_import("praxis.pytypes.JTensor")
normalizations = _safe_import("praxis.layers.normalizations")
transformers = _safe_import("praxis.layers.transformers")

make_future_dataframe = _safe_import("utilsforecast.processing.make_future_dataframe")

import numpy as np

from sktime.libs.timesfm import patched_decoder, xreg_lib

_TOL = 1e-6


@dataclasses.dataclass(kw_only=True)
class TimesFmHparams:
    """Hyperparameters used to configure TimesFM inference.

    Parameters
    ----------
    context_len : int, default=512
        Maximum context length processed by the model.
    horizon_len : int, default=128
        Forecast horizon.
    input_patch_len : int, default=32
        Input patch length.
    output_patch_len : int, default=128
        Number of forecast points decoded per patch.
    num_layers : int, default=20
        Number of transformer layers.
    num_heads : int, default=16
        Number of attention heads.
    model_dims : int, default=1280
        Model dimensionality.
    per_core_batch_size : int, default=32
        Inference batch size per device.
    backend : {"cpu", "gpu", "tpu"}, default="cpu"
        JAX backend.
    quantiles : sequence of float or None, default=TimesFM quantile grid
        Quantile levels emitted by the model.
    use_positional_embedding : bool, default=True
        Whether to add positional embeddings to the input patches.
    point_forecast_mode : {"mean", "median"}, default="mean"
        Statistic used for the point forecast returned by :meth:`TimesFm.forecast`.
    verbose : bool, default=True
        Whether model initialization and loading progress is printed.
    """

    context_len: int = 512
    horizon_len: int = 128
    input_patch_len: int = 32
    output_patch_len: int = 128
    num_layers: int = 20
    num_heads: int = 16
    model_dims: int = 1280
    per_core_batch_size: int = 32
    backend: Literal["cpu", "gpu", "tpu"] = "cpu"
    quantiles: Sequence[float] | None = dataclasses.field(
        default_factory=lambda: list(patched_decoder.DEFAULT_QUANTILES)
    )
    use_positional_embedding: bool = True
    point_forecast_mode: Literal["mean", "median"] = "mean"
    verbose: bool = True


@dataclasses.dataclass(kw_only=True)
class TimesFmCheckpoint:
    """Checkpoint used to initialize TimesFM.

    Parameters
    ----------
    version : str, default="jax"
        Checkpoint implementation. The vendored fork supports JAX checkpoints.
    path : str or None, default=None
        Local path to the checkpoint directory.
    huggingface_repo_id : str or None, default=None
        Hugging Face repository containing the checkpoint.
    type : object or None, default=None
        Optional Pax checkpoint type; defaults to Flax.
    step : int or None, default=None
        Optional checkpoint step to restore.
    local_dir : str or None, default=None
        Optional local directory for the Hugging Face snapshot.
    """

    version: str = "jax"
    path: str | None = None
    huggingface_repo_id: str | None = None
    type: Any = None
    step: int | None = None
    local_dir: str | None = None


def process_group(key, group, value_name, forecast_context_len):
    """process_group."""
    group = group.tail(forecast_context_len)
    return np.array(group[value_name], dtype=np.float32), key


def moving_average(arr, window_size):
    """moving_average."""
    # Pad with zeros to handle initial window positions
    arr_padded = np.pad(arr, (window_size - 1, 0), "constant")
    smoothed_arr = np.convolve(arr_padded, np.ones(window_size), "valid") / window_size
    return [smoothed_arr, arr - smoothed_arr]


def freq_map(freq):
    """freq_map."""
    freq = str.upper(freq)
    if (
        freq.endswith("H")
        or freq.endswith("T")
        or freq.endswith("MIN")
        or freq.endswith("D")
        or freq.endswith("B")
        or freq.endswith("U")
    ):
        return 0
    elif freq.endswith(("W", "M", "MS")):
        return 1
    elif freq.endswith("Y") or freq.endswith("Q"):
        return 2
    else:
        raise ValueError(f"Invalid frequency: {freq}")


# Per time series normalization: forward.
def _normalize(batch):
    stats = [(np.mean(x), np.where((w := np.std(x)) > _TOL, w, 1.0)) for x in batch]
    new_batch = [(x - stat[0]) / stat[1] for x, stat in zip(batch, stats)]
    return new_batch, stats


# Per time series normalization: inverse.
def _renormalize(batch, stats):
    return [x * stat[1] + stat[0] for x, stat in zip(batch, stats)]


class TimesFm:
    """TimesFM."""

    def _logging(self, s):
        if self._verbose:
            print(s)

    def __init__(
        self,
        hparams: TimesFmHparams,
        checkpoint: TimesFmCheckpoint,
    ):
        if checkpoint.version != "jax":
            raise ValueError("The vendored TimesFM fork supports JAX checkpoints only.")

        self.hparams = hparams
        self.per_core_batch_size = hparams.per_core_batch_size
        self.backend = hparams.backend
        if self.backend == "cpu":
            jax.config.update("jax_platforms", self.backend)
        self.num_devices = jax.local_device_count(self.backend)
        self.global_batch_size = self.per_core_batch_size * self.num_devices

        self.context_len = hparams.context_len
        self.horizon_len = hparams.horizon_len
        self.input_patch_len = hparams.input_patch_len
        self.output_patch_len = hparams.output_patch_len
        self.num_layers = hparams.num_layers
        self.num_heads = hparams.num_heads
        self.model_dims = hparams.model_dims
        self.quantiles = (
            patched_decoder.DEFAULT_QUANTILES
            if hparams.quantiles is None
            else hparams.quantiles
        )
        self.use_pos_emb = hparams.use_positional_embedding
        self.point_forecast_mode = hparams.point_forecast_mode
        self._median_index = -1
        self._verbose = hparams.verbose
        self._horizon_start = self.context_len - self.input_patch_len

        self.mesh_shape = [1, self.num_devices, 1]
        self.mesh_name = ["replica", "data", "mdl"]

        self.model_p = Config(
            patched_decoder.PatchedTimeSeriesDecoder,
            name="patched_decoder",
            horizon_len=self.output_patch_len,
            patch_len=self.input_patch_len,
            model_dims=self.model_dims,
            hidden_dims=self.model_dims,
            residual_block_tpl=Config(patched_decoder.ResidualBlock),
            quantiles=self.quantiles,
            use_freq=True,
            use_pos_emb=self.use_pos_emb,
            stacked_transformer_params_tpl=Config(
                transformers.StackedTransformer,
                num_heads=self.num_heads,
                num_layers=self.num_layers,
                transformer_layer_params_tpl=Config(
                    transformers.Transformer,
                    ln_tpl=Config(
                        normalizations.RmsNorm,
                    ),
                ),
            ),
        )

        self._key1, self._key2 = jax.random.split(jax.random.PRNGKey(42))
        self._model = None
        self._train_state = None
        self._pmapped_decode = None
        self._eval_context = JaxContext.HParams(do_eval=True)
        try:
            multiprocessing.set_start_method("spawn")
        except RuntimeError:
            print("Multiprocessing context has already been set.")

        if checkpoint.path is not None or checkpoint.huggingface_repo_id is not None:
            self.load_from_checkpoint(checkpoint)
        else:
            self.init_from_random_weights()

    def _get_sample_inputs(self):
        return {
            "input_ts": jnp.zeros(
                (
                    self.per_core_batch_size,
                    self.context_len + self.output_patch_len,
                ),
                dtype=jnp.float32,
            ),
            "input_padding": jnp.zeros(
                (
                    self.per_core_batch_size,
                    self.context_len + self.output_patch_len,
                ),
                dtype=jnp.float32,
            ),
            "freq": jnp.zeros(
                (
                    self.per_core_batch_size,
                    1,
                ),
                dtype=jnp.int32,
            ),
        }

    def load_from_checkpoint(self, checkpoint: TimesFmCheckpoint):
        """Load a checkpoint and compile the decoder."""
        checkpoint_path = checkpoint.path
        if checkpoint_path is None:
            if checkpoint.huggingface_repo_id is None:
                raise ValueError(
                    "A Hugging Face repository ID or checkpoint path is required."
                )
            download_kwargs = {"repo_id": checkpoint.huggingface_repo_id}
            if checkpoint.local_dir is not None:
                download_kwargs["local_dir"] = checkpoint.local_dir
            checkpoint_path = path.join(
                snapshot_download(**download_kwargs), "checkpoints"
            )
        checkpoint_type = FLAX if checkpoint.type is None else checkpoint.type

        #  Initialize the model weights.
        self._logging("Constructing model weights.")
        start_time = time.time()
        self._model = instantiate(self.model_p)
        var_weight_hparams = self._model.abstract_init_with_metadata(
            self._get_sample_inputs(), do_eval=True
        )
        train_state_partition_specs = create_state_partition_specs(
            var_weight_hparams,
            mesh_shape=self.mesh_shape,
            mesh_axis_names=self.mesh_name,
            discard_opt_states=True,
            learners=None,
        )
        train_state_local_shapes = create_state_unpadded_shapes(
            var_weight_hparams,
            discard_opt_states=True,
            learners=None,
        )
        self._logging(
            f"Constructed model weights in {time.time() - start_time:.2f} seconds."
        )

        # Load the model weights.
        self._logging(f"Restoring checkpoint from {checkpoint_path}.")
        start_time = time.time()
        self._train_state = restore_checkpoint(
            train_state_local_shapes,
            checkpoint_dir=checkpoint_path,
            checkpoint_type=checkpoint_type,
            state_specs=train_state_partition_specs,
            step=checkpoint.step,
        )
        self._logging(f"Restored checkpoint in {time.time() - start_time:.2f} seconds.")
        self.jit_decode()

    def init_from_random_weights(self):
        """Initialize the model with random weights and compile the decoder."""
        self._logging("Constructing random model weights.")
        start_time = time.time()
        self._model = instantiate(self.model_p)
        sample_inputs = self._get_sample_inputs()
        var_weight_hparams = self._model.abstract_init_with_metadata(
            sample_inputs, do_eval=True
        )
        with JaxContext.new_context(hparams=self._eval_context):
            mdl_vars = self._model.init(
                {
                    PARAMS: self._key1,
                    RANDOM: self._key2,
                },
                sample_inputs,
            )
        self._train_state = create_state(
            mdl_vars,
            var_weight_hparams,
            discard_opt_states=True,
            learners=None,
        )
        self._logging(
            f"Constructed random model weights in {time.time() - start_time:.2f} "
            "seconds."
        )
        self.jit_decode()

    def jit_decode(self):
        """Jitting decoding function."""

        # Initialize and jit the decode fn.
        def _decode(inputs):
            assert self._model is not None
            assert self._train_state is not None
            return self._model.apply(
                self._train_state.mdl_vars,
                inputs,
                horizon_len=self.horizon_len,
                output_patch_len=self.output_patch_len,
                max_len=self.context_len,
                return_forecast_on_context=True,
                rngs={
                    PARAMS: self._key1,
                    RANDOM: self._key2,
                },
                method=self._model.decode,
            )

        self._logging("Jitting decoding.")
        start_time = time.time()
        self._pmapped_decode = jax.pmap(
            _decode,
            axis_name="batch",
            devices=jax.devices(self.backend),
            backend=self.backend,
            axis_size=self.num_devices,
        )
        with JaxContext.new_context(hparams=self._eval_context):
            _ = self._pmapped_decode(
                NestedMap(
                    {
                        "input_ts": jnp.zeros(
                            (
                                self.num_devices,
                                self.per_core_batch_size,
                                self.context_len,
                            ),
                            dtype=jnp.float32,
                        ),
                        "input_padding": jnp.zeros(
                            (
                                self.num_devices,
                                self.per_core_batch_size,
                                self.context_len + self.horizon_len,
                            ),
                            dtype=jnp.float32,
                        ),
                        "date_features": None,
                        "freq": jnp.zeros(
                            (self.num_devices, self.per_core_batch_size, 1),
                            dtype=jnp.int32,
                        ),
                    }
                )
            )
        self._logging(f"Jitted decoding in {time.time() - start_time:.2f} seconds.")

    def _preprocess(self, inputs, freq):
        input_ts, input_padding, inp_freq = [], [], []

        pmap_pad = (
            (len(inputs) - 1) // self.global_batch_size + 1
        ) * self.global_batch_size - len(inputs)

        for i, ts in enumerate(inputs):
            input_len = ts.shape[0]
            padding = np.zeros(shape=(input_len + self.horizon_len,), dtype=float)
            if input_len < self.context_len:
                num_front_pad = self.context_len - input_len
                ts = np.concatenate(
                    [np.zeros(shape=(num_front_pad,), dtype=float), ts], axis=0
                )
                padding = np.concatenate(
                    [np.ones(shape=(num_front_pad,), dtype=float), padding], axis=0
                )
            elif input_len > self.context_len:
                ts = ts[-self.context_len :]
                padding = padding[-(self.context_len + self.horizon_len) :]

            input_ts.append(ts)
            input_padding.append(padding)
            inp_freq.append(freq[i])

        # Padding the remainder batch.
        for _ in range(pmap_pad):
            input_ts.append(input_ts[-1])
            input_padding.append(input_padding[-1])
            inp_freq.append(inp_freq[-1])

        return (
            np.stack(input_ts, axis=0),
            np.stack(input_padding, axis=0),
            np.array(inp_freq).astype(np.int32).reshape(-1, 1),
            pmap_pad,
        )

    def forecast(
        self,
        inputs,
        freq=None,
        window_size=None,
        forecast_context_len=None,
        return_forecast_on_context=False,
    ):
        """Forecast."""
        if not self._train_state or not self._model:
            raise ValueError(
                "Checkpoint not loaded. Call `load_from_checkpoint` before `forecast`."
            )
        if forecast_context_len is None:
            forecast_context_len = self.context_len
        inputs = [np.array(ts)[-forecast_context_len:] for ts in inputs]
        inp_min = np.min([np.min(ts) for ts in inputs])

        if window_size is not None:
            new_inputs = []
            for ts in inputs:
                new_inputs.extend(moving_average(ts, window_size))
            inputs = new_inputs

        if freq is None:
            logging.info("No frequency provided via `freq`. Default to high (0).")
            freq = [0] * len(inputs)

        input_ts, input_padding, inp_freq, pmap_pad = self._preprocess(inputs, freq)
        with JaxContext.new_context(hparams=self._eval_context):
            mean_outputs = []
            full_outputs = []
            assert input_ts.shape[0] % self.global_batch_size == 0
            for i in range(input_ts.shape[0] // self.global_batch_size):
                input_ts_in = jnp.array(
                    input_ts[
                        i * self.global_batch_size : (i + 1) * self.global_batch_size
                    ]
                )
                input_padding_in = jnp.array(
                    input_padding[
                        i * self.global_batch_size : (i + 1) * self.global_batch_size
                    ],
                )
                inp_freq_in = jnp.array(
                    inp_freq[
                        i * self.global_batch_size : (i + 1) * self.global_batch_size, :
                    ],
                    dtype=jnp.int32,
                )
                pmapped_inputs = NestedMap(
                    {
                        "input_ts": es.jax_einshape(
                            "(db)...->db...",
                            input_ts_in,
                            d=self.num_devices,
                        ),
                        "input_padding": es.jax_einshape(
                            "(db)...->db...",
                            input_padding_in,
                            d=self.num_devices,
                        ),
                        "date_features": None,
                        "freq": es.jax_einshape(
                            "(db)...->db...",
                            inp_freq_in,
                            d=self.num_devices,
                        ),
                    }
                )
                mean_output, full_output = self._pmapped_decode(pmapped_inputs)
                if not return_forecast_on_context:
                    mean_output = mean_output[:, :, self._horizon_start :, ...]
                    full_output = full_output[:, :, self._horizon_start :, ...]
                mean_output = es.jax_einshape(
                    "db...->(db)...", mean_output, d=self.num_devices
                )
                full_output = es.jax_einshape(
                    "db...->(db)...", full_output, d=self.num_devices
                )
                mean_output = np.array(mean_output)
                full_output = np.array(full_output)
                mean_outputs.append(mean_output)
                full_outputs.append(full_output)

        mean_outputs = np.concatenate(mean_outputs, axis=0)
        full_outputs = np.concatenate(full_outputs, axis=0)

        if pmap_pad > 0:
            mean_outputs = mean_outputs[:-pmap_pad, ...]
            full_outputs = full_outputs[:-pmap_pad, ...]

        if window_size is not None:
            mean_outputs = mean_outputs[0::2, ...] + mean_outputs[1::2, ...]
            full_outputs = full_outputs[0::2, ...] + full_outputs[1::2, ...]
        if inp_min >= 0:
            mean_outputs = np.maximum(mean_outputs, 0.0)
            full_outputs = np.maximum(full_outputs, 0.0)
        if self.point_forecast_mode == "mean":
            return mean_outputs, full_outputs
        if self.point_forecast_mode == "median":
            if self._median_index == -1:
                for i, quantile in enumerate(self.quantiles):
                    if quantile == 0.5:
                        self._median_index = i
                        break
                if self._median_index == -1:
                    raise ValueError(
                        "Median (0.5) is not found in the model quantiles:"
                        f" {self.quantiles}. Please check the hparams."
                    )
            return full_outputs[:, :, 1 + self._median_index], full_outputs
        raise ValueError(
            "Unsupported point forecast mode:"
            f" {self.point_forecast_mode}. Use 'mean' or 'median'."
        )

    def forecast_with_covariates(
        self,
        inputs,
        dynamic_numerical_covariates=None,
        dynamic_categorical_covariates=None,
        static_numerical_covariates=None,
        static_categorical_covariates=None,
        freq=None,
        window_size=None,
        forecast_context_len=None,
        xreg_mode="xreg + timesfm",
        normalize_xreg_target_per_input=True,
        ridge=0.0,
        max_rows_per_col=0,
        force_on_cpu=False,
    ):
        """forecast_with_covariates."""
        # Verify and bookkeep covariates.
        if not (
            dynamic_numerical_covariates
            or dynamic_categorical_covariates
            or static_numerical_covariates
            or static_categorical_covariates
        ):
            raise ValueError(
                "At least one of dynamic_numerical_covariates,"
                " dynamic_categorical_covariates, static_numerical_covariates,"
                " static_categorical_covariates must be set."
            )

        # Track the lengths of (1) each input, (2) the part that can be used in the
        # linear model, and (3) the horizon.
        input_lens, train_lens, test_lens = [], [], []

        for i, input_ts in enumerate(inputs):
            input_len = len(input_ts)
            input_lens.append(input_len)

            if xreg_mode == "timesfm + xreg":
                # For fitting residuals, no TimesFM forecast on the first patch.
                train_lens.append(max(0, input_len - self.input_patch_len))
            elif xreg_mode == "xreg + timesfm":
                train_lens.append(input_len)
            else:
                raise ValueError(f"Unsupported mode: {xreg_mode}")

            if dynamic_numerical_covariates:
                test_lens.append(
                    len(list(dynamic_numerical_covariates.values())[0][i]) - input_len
                )
            elif dynamic_categorical_covariates:
                test_lens.append(
                    len(list(dynamic_categorical_covariates.values())[0][i]) - input_len
                )
            else:
                test_lens.append(self.horizon_len)

            if test_lens[-1] > self.horizon_len:
                raise ValueError(
                    "Forecast requested longer horizon than the model definition "
                    f"supports: {test_lens[-1]} vs {self.horizon_len}."
                )

        # Prepare the covariates into train and test.
        train_dynamic_numerical_covariates = collections.defaultdict(list)
        test_dynamic_numerical_covariates = collections.defaultdict(list)
        train_dynamic_categorical_covariates = collections.defaultdict(list)
        test_dynamic_categorical_covariates = collections.defaultdict(list)
        for covariates, train_covariates, test_covariates in (
            (
                dynamic_numerical_covariates,
                train_dynamic_numerical_covariates,
                test_dynamic_numerical_covariates,
            ),
            (
                dynamic_categorical_covariates,
                train_dynamic_categorical_covariates,
                test_dynamic_categorical_covariates,
            ),
        ):
            if not covariates:
                continue
            for covariate_name, covariate_values in covariates.items():
                for input_len, train_len, covariate_value in zip(
                    input_lens, train_lens, covariate_values
                ):
                    train_covariates[covariate_name].append(
                        covariate_value[(input_len - train_len) : input_len]
                    )
                    test_covariates[covariate_name].append(covariate_value[input_len:])

        # Fit models.
        if xreg_mode == "timesfm + xreg":
            # Forecast via TimesFM then fit a model on the residuals.
            mean_outputs, _ = self.forecast(
                inputs,
                freq,
                window_size,
                forecast_context_len,
                return_forecast_on_context=True,
            )
            targets = [
                (
                    np.array(input_ts)[-train_len:]
                    - mean_output[
                        (self._horizon_start - train_len) : self._horizon_start
                    ]
                )
                for input_ts, mean_output, train_len in zip(
                    inputs, mean_outputs, train_lens
                )
            ]
            per_instance_stats = None
            if normalize_xreg_target_per_input:
                targets, per_instance_stats = _normalize(targets)
            xregs = xreg_lib.BatchedInContextXRegLinear(
                targets=targets,
                train_lens=train_lens,
                test_lens=test_lens,
                train_dynamic_numerical_covariates=train_dynamic_numerical_covariates,
                test_dynamic_numerical_covariates=test_dynamic_numerical_covariates,
                train_dynamic_categorical_covariates=train_dynamic_categorical_covariates,
                test_dynamic_categorical_covariates=test_dynamic_categorical_covariates,
                static_numerical_covariates=static_numerical_covariates,
                static_categorical_covariates=static_categorical_covariates,
            ).fit(
                ridge=ridge,
                one_hot_encoder_drop=None if ridge > 0 else "first",
                max_rows_per_col=max_rows_per_col,
                force_on_cpu=force_on_cpu,
                debug_info=False,
                assert_covariates=True,
                assert_covariate_shapes=True,
            )
            if normalize_xreg_target_per_input:
                xregs = _renormalize(xregs, per_instance_stats)
            outputs = [
                (
                    mean_output[self._horizon_start : (self._horizon_start + test_len)]
                    + xreg
                )
                for mean_output, test_len, xreg in zip(mean_outputs, test_lens, xregs)
            ]

        else:
            # Fit a model on the targets then forecast on the residuals via TimesFM.
            targets = [
                np.array(input_ts)[-train_len:]
                for input_ts, train_len in zip(inputs, train_lens)
            ]
            per_instance_stats = None
            if normalize_xreg_target_per_input:
                targets, per_instance_stats = _normalize(targets)
            xregs, xregs_on_context, _, _, _ = xreg_lib.BatchedInContextXRegLinear(
                targets=targets,
                train_lens=train_lens,
                test_lens=test_lens,
                train_dynamic_numerical_covariates=train_dynamic_numerical_covariates,
                test_dynamic_numerical_covariates=test_dynamic_numerical_covariates,
                train_dynamic_categorical_covariates=train_dynamic_categorical_covariates,
                test_dynamic_categorical_covariates=test_dynamic_categorical_covariates,
                static_numerical_covariates=static_numerical_covariates,
                static_categorical_covariates=static_categorical_covariates,
            ).fit(
                ridge=ridge,
                one_hot_encoder_drop=None if ridge > 0 else "first",
                max_rows_per_col=max_rows_per_col,
                force_on_cpu=force_on_cpu,
                debug_info=True,
                assert_covariates=True,
                assert_covariate_shapes=True,
            )
            mean_outputs, _ = self.forecast(
                [
                    target - xreg_on_context
                    for target, xreg_on_context in zip(targets, xregs_on_context)
                ],
                freq,
                window_size,
                forecast_context_len,
                return_forecast_on_context=True,
            )
            outputs = [
                (
                    mean_output[self._horizon_start : (self._horizon_start + test_len)]
                    + xreg
                )
                for mean_output, test_len, xreg in zip(mean_outputs, test_lens, xregs)
            ]
            if normalize_xreg_target_per_input:
                outputs = _renormalize(outputs, per_instance_stats)

        return outputs, xregs

    def forecast_on_df(
        self,
        inputs,
        freq,
        forecast_context_len=0,
        value_name="values",
        model_name="timesfm",
        window_size=None,
        num_jobs=1,
        verbose=True,
    ):
        """forecast_on_df."""
        if not (
            "unique_id" in inputs.columns
            and "ds" in inputs.columns
            and value_name in inputs.columns
        ):
            raise ValueError(
                f"DataFrame must have unique_id, ds and {value_name} columns."
            )
        if not forecast_context_len:
            forecast_context_len = self.context_len
        logging.info("Preprocessing dataframe.")
        df_sorted = inputs.sort_values(by=["unique_id", "ds"])
        new_inputs = []
        uids = []
        if num_jobs == 1:
            if verbose:
                print("Processing dataframe with single process.")
            for key, group in df_sorted.groupby("unique_id"):
                inp, uid = process_group(
                    key,
                    group,
                    value_name,
                    forecast_context_len,
                )
                new_inputs.append(inp)
                uids.append(uid)
        else:
            if num_jobs == -1:
                num_jobs = multiprocessing.cpu_count()
            if verbose:
                print("Processing dataframe with multiple processes.")
            with multiprocessing.Pool(processes=num_jobs) as pool:
                results = pool.starmap(
                    process_group,
                    [
                        (key, group, value_name, forecast_context_len)
                        for key, group in df_sorted.groupby("unique_id")
                    ],
                )
            new_inputs, uids = zip(*results)
        if verbose:
            print("Finished preprocessing dataframe.")
        freq_inps = [freq_map(freq)] * len(new_inputs)
        _, full_forecast = self.forecast(
            new_inputs, freq=freq_inps, window_size=window_size
        )
        if verbose:
            print("Finished forecasting.")
        fcst_df = make_future_dataframe(
            uids=uids,
            last_times=df_sorted.groupby("unique_id")["ds"].tail(1),
            h=self.horizon_len,
            freq=freq,
        )
        fcst_df[model_name] = full_forecast[:, 0 : self.horizon_len, 0].reshape(-1, 1)

        if self._model.quantiles is not None:
            for i, q in enumerate(self._model.quantiles):
                q_col = f"{model_name}-q-{q}"
                fcst_df[q_col] = full_forecast[:, 0 : self.horizon_len, 1 + i].reshape(
                    -1, 1
                )
                if q == 0.5:
                    fcst_df[model_name] = fcst_df[q_col]
        logging.info("Finished creating output dataframe.")
        return fcst_df
