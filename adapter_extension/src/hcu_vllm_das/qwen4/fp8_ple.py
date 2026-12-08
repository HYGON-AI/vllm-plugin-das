# SPDX-License-Identifier: Apache-2.0
"""Keep checkpoint-resident BF16 PLE projections in their original precision."""

import copy
import functools
import json
from pathlib import Path


@functools.lru_cache(maxsize=16)
def checkpoint_has_bf16_ple_projection(model_path: str, layer_idx: int) -> bool:
    """Inspect safetensors metadata, without materializing model weights.

    Some compressed-tensors exports target every Linear but leave the two PLE
    projections in BF16. Creating an FP8 runtime projection for those tensors
    silently casts the weights and leaves the scale parameters uninitialized.
    Only override the scheme when both serialized projections prove BF16.
    """
    from safetensors import safe_open

    directory = Path(model_path)
    index_path = directory / "model.safetensors.index.json"
    if not index_path.is_file():
        return False
    weight_map = json.loads(index_path.read_text())["weight_map"]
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
        if isinstance(
            quant_config, CompressedTensorsConfig
        ) and checkpoint_has_bf16_ple_projection(
            str(vllm_config.model_config.model), layer_idx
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
