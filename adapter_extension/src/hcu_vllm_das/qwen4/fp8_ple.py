# SPDX-License-Identifier: Apache-2.0
"""Keep checkpoint-resident BF16 PLE projections in their original precision."""

import copy
import functools
from types import MethodType


@functools.lru_cache(maxsize=16)
def _resolve_weight_files(
    model_path, revision, download_dir, ignore_patterns, load_format="auto"
):
    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    if load_format == "runai_streamer":
        from vllm.model_executor.model_loader.runai_streamer_loader import (
            RunaiModelStreamerLoader,
        )

        loader = RunaiModelStreamerLoader(
            LoadConfig(
                load_format=load_format,
                download_dir=download_dir,
                ignore_patterns=list(ignore_patterns),
            )
        )
        files = loader._prepare_weights(model_path, revision)
        return tuple(files)
    if load_format not in (
        "auto",
        "hf",
        "safetensors",
        "fastsafetensors",
        "instanttensor",
        "mistral",
    ):
        return None

    loader = DefaultModelLoader(
        LoadConfig(
            load_format=load_format,
            download_dir=download_dir,
            ignore_patterns=list(ignore_patterns),
        )
    )
    _, files, use_safetensors, _ = loader._prepare_weights(
        model_path,
        subfolder=None,
        revision=revision,
        fall_back_to_pt=True,
        allow_patterns_overrides=None,
    )
    return tuple(files) if use_safetensors else None


def _checkpoint_files(vllm_config):
    model_config = vllm_config.model_config
    load_config = vllm_config.load_config
    ignore_patterns = load_config.ignore_patterns or ()
    if isinstance(ignore_patterns, str):
        ignore_patterns = (ignore_patterns,)
    # DefaultModelLoader constructs its primary Source from model. RunAI
    # explicitly supports a separate model_weights override.
    model_path = model_config.model
    if load_config.load_format == "runai_streamer" and model_config.model_weights:
        model_path = model_config.model_weights
    return _resolve_weight_files(
        str(model_path),
        model_config.revision,
        load_config.download_dir,
        tuple(ignore_patterns),
        load_config.load_format,
    )


@functools.lru_cache(maxsize=16)
def _projection_metadata(weight_files):
    """Read the headers Core selected, including its chosen checkpoint format."""
    from safetensors import safe_open
    from vllm.transformers_utils.runai_utils import is_runai_obj_uri

    metadata = {}

    def record(key, dtype):
        if not any(
            key.endswith(f".ple.{projection}.{parameter}")
            for projection in ("key_proj", "value_proj", "kv_proj")
            for parameter in ("weight", "weight_scale")
        ):
            return
        if key in metadata:
            raise ValueError(f"Duplicate PLE projection in selected weights: {key}")
        metadata[key] = dtype

    remote_files = [path for path in weight_files if is_runai_obj_uri(path)]
    if remote_files:
        from runai_model_streamer import DistributedStreamer
        from runai_model_streamer.safetensors_streamer.safetensors_pytorch import (
            prepare_request,
        )

        # Use the same backend and header-range reader as Core's RunAI loader;
        # no tensor payloads are fetched to decide the projection layout.
        with DistributedStreamer() as streamer:
            headers = prepare_request(streamer, remote_files, None)
        for _, tensors, _ in headers:
            for tensor in tensors:
                record(tensor.name, tensor.dtype)

    for path in weight_files:
        if is_runai_obj_uri(path):
            continue
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            keys = checkpoint.keys()
            for key in keys:
                if ".ple." in key:
                    record(key, checkpoint.get_slice(key).get_dtype())
    return metadata


@functools.lru_cache(maxsize=16)
def checkpoint_has_bf16_ple_projection(weight_files, layer_idx: int) -> bool:
    """Inspect safetensors metadata, without materializing model weights.

    Some compressed-tensors exports target every Linear but leave the two PLE
    projections in BF16. Creating an FP8 runtime projection for those tensors
    silently casts the weights and leaves the scale parameters uninitialized.
    Only override the scheme when the fused projection or both split projections
    prove BF16. Every representation present must agree on that layout.
    """
    if weight_files is None:
        return False

    metadata = _projection_metadata(weight_files)
    keys = {}
    for projection in ("key_proj", "value_proj", "kv_proj"):
        suffix = f"layers.{layer_idx}.ple.{projection}.weight"
        matches = [
            name for name in metadata if name == suffix or name.endswith("." + suffix)
        ]
        if len(matches) > 1:
            return False
        if matches:
            keys[projection] = matches[0]
    if "kv_proj" not in keys and not {"key_proj", "value_proj"}.issubset(keys):
        return False
    if any(metadata[key] != "BF16" for key in keys.values()):
        return False
    if any(
        key.removesuffix(".weight") + ".weight_scale" in metadata
        for key in keys.values()
    ):
        raise ValueError("BF16 PLE projections unexpectedly contain FP8 weight scales")
    return True


def reset_checkpoint_metadata():
    """A new model must resolve its checkpoint again, even at the same path."""
    _resolve_weight_files.cache_clear()
    _projection_metadata.cache_clear()
    checkpoint_has_bf16_ple_projection.cache_clear()


def _guard_projection_layout(projection):
    """Refuse dummy-to-checkpoint layout changes before the weight is copied."""
    import torch

    weight = getattr(projection, "weight", None)
    float_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if weight is None or weight.dtype in float_dtypes:
        return
    original = weight.weight_loader

    def validate(loaded_weight):
        if loaded_weight.dtype in float_dtypes:
            raise ValueError(
                "Qwen4 PLE checkpoint projection has an incompatible quantized "
                "layout; restart with the real checkpoint load format so BF16 "
                "projections can be identified before model construction"
            )

    if isinstance(original, MethodType) and original.__self__ is projection:
        # Core strips/rebinds MethodType owners when retaining reload metadata.
        # Keep only the unbound function in both the closure and __wrapped__.
        unbound = original.__func__

        @functools.wraps(unbound)
        def load_weight(self, param, loaded_weight, *args, **kwargs):
            validate(loaded_weight)
            return unbound(self, param, loaded_weight, *args, **kwargs)

        weight.weight_loader = MethodType(load_weight, projection)
    else:

        @functools.wraps(original)
        def load_weight(param, loaded_weight, *args, **kwargs):
            validate(loaded_weight)
            return original(param, loaded_weight, *args, **kwargs)

        weight.weight_loader = load_weight


def install(ple_layer_cls):
    """Apply a PLE-local config copy; retain the original embedding scheme."""
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    original = ple_layer_cls.__init__
    if getattr(original, "_hcu_checkpoint_ple_precision", False):
        return

    @functools.wraps(original)
    def initialize(
        self,
        config,
        vllm_config,
        layer_idx=0,
        ple_dense_layer_id=None,
        prefix="",
        use_sequence_parallel=False,
    ):
        quant_config = vllm_config.quant_config
        # Dummy loading must not fetch weights, even for config-only Hub caches.
        if (
            vllm_config.load_config.load_format != "dummy"
            and isinstance(quant_config, CompressedTensorsConfig)
            and checkpoint_has_bf16_ple_projection(
                _checkpoint_files(vllm_config), layer_idx
            )
        ):
            quant_config = copy.copy(quant_config)
            # Include serialized shard names for fused-module ignore matching.
            quant_config.ignore = [
                *quant_config.ignore,
                f"{prefix}.kv_proj",
                f"{prefix}.key_proj",
                f"{prefix}.value_proj",
            ]
            vllm_config = copy.copy(vllm_config)
            vllm_config.quant_config = quant_config
        original(
            self,
            config,
            vllm_config,
            layer_idx=layer_idx,
            ple_dense_layer_id=ple_dense_layer_id,
            prefix=prefix,
            use_sequence_parallel=use_sequence_parallel,
        )
        if isinstance(quant_config, CompressedTensorsConfig):
            projection = getattr(self, "kv_proj", None)
            if projection is not None:
                _guard_projection_layout(projection)

    initialize._hcu_checkpoint_ple_precision = True
    ple_layer_cls.__init__ = initialize
