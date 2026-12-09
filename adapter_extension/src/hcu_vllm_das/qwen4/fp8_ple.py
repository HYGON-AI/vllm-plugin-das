# SPDX-License-Identifier: Apache-2.0
"""Keep checkpoint-resident BF16 PLE projections in their original precision."""

import copy
import functools
import json
from pathlib import Path


@functools.lru_cache(maxsize=16)
def _resolve_weight_directory(
    model_path, revision, download_dir, ignore_patterns, load_format="auto"
):
    if load_format not in (
        "auto", "hf", "safetensors", "fastsafetensors", "instanttensor", "mistral"
    ):
        return None
    if Path(model_path).is_dir():
        return model_path

    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    loader = DefaultModelLoader(
        LoadConfig(
            load_format=load_format,
            download_dir=download_dir,
            ignore_patterns=list(ignore_patterns),
        )
    )
    directory, _, use_safetensors, _ = loader._prepare_weights(
        model_path,
        subfolder=None,
        revision=revision,
        fall_back_to_pt=True,
        allow_patterns_overrides=None,
    )
    return directory if use_safetensors else None


def _checkpoint_directory(vllm_config):
    model_config = vllm_config.model_config
    load_config = vllm_config.load_config
    ignore_patterns = load_config.ignore_patterns or ()
    if isinstance(ignore_patterns, str):
        ignore_patterns = (ignore_patterns,)
    return _resolve_weight_directory(
        str(model_config.model_weights or model_config.model),
        model_config.revision,
        load_config.download_dir,
        tuple(ignore_patterns),
        load_config.load_format,
    )


@functools.lru_cache(maxsize=16)
def checkpoint_has_bf16_ple_projection(model_path: str | None, layer_idx: int) -> bool:
    """Inspect safetensors metadata, without materializing model weights.

    Some compressed-tensors exports target every Linear but leave the two PLE
    projections in BF16. Creating an FP8 runtime projection for those tensors
    silently casts the weights and leaves the scale parameters uninitialized.
    Only override the scheme when both serialized projections prove BF16.
    """
    if model_path is None:
        return False

    from safetensors import safe_open

    directory = Path(model_path)
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        # Hub repositories may store the whole checkpoint in a single file.
        weights = list(directory.glob("*.safetensors"))
        if len(weights) != 1:
            return False
        with safe_open(str(weights[0]), framework="pt", device="cpu") as f:
            weight_map = dict.fromkeys(f.keys(), weights[0].name)
    keys = []
    for projection in ("key_proj", "value_proj"):
        suffix = f"layers.{layer_idx}.ple.{projection}.weight"
        matches = [
            name for name in weight_map if name == suffix or name.endswith("." + suffix)
        ]
        if len(matches) != 1:
            return False
        keys.append(matches[0])
    dtypes = []
    for key in keys:
        with safe_open(
            str(directory / weight_map[key]), framework="pt", device="cpu"
        ) as f:
            dtypes.append(f.get_slice(key).get_dtype())
    if dtypes != ["BF16", "BF16"]:
        return False
    if any(key.removesuffix(".weight") + ".weight_scale" in weight_map for key in keys):
        raise ValueError("BF16 PLE projections unexpectedly contain FP8 weight scales")
    return True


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
                _checkpoint_directory(vllm_config), layer_idx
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

    initialize._hcu_checkpoint_ple_precision = True
    ple_layer_cls.__init__ = initialize
