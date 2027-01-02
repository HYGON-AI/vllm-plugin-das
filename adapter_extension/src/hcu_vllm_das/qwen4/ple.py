# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plugin PLE formats and checkpoint quantization selection."""

from __future__ import annotations

from weakref import ref

import torch
from compressed_tensors.quantization import QuantizationArgs
from hcu_adapter.infra import hcu_env
from torch import nn
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.inc import INCConfig
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMixedPrecisionConfig,
    ModelOptQuantConfigBase,
)
from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.model_loader.reload.layerwise import (
    LOADING_LAYERS,
    _place_kernel_tensors,
    get_layerwise_info,
)
from vllm.model_executor.parameter import (
    ChannelQuantScaleParameter,
    ModelWeightParameter,
)
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEEmbedding,
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEFp8EmbeddingMethod,
    Qwen4ExpPLENvFp4EmbeddingMethod,
    Qwen4ExpPLEPinnedHostEmbedding,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

logger = init_logger(__name__)


def _row_bounds(layer, broadcast):
    if broadcast:
        return 0, layer.org_vocab_size
    indices = layer.shard_indices
    return indices.org_vocab_start_index, indices.org_vocab_end_index


def record_row_interval(coverage, layer, name, checkpoint_start=None, rows=None, *, broadcast=False):
    if name not in coverage:
        return
    start, end = _row_bounds(layer, broadcast)
    if checkpoint_start is not None:
        start = max(start, checkpoint_start)
        end = min(end, checkpoint_start + rows)
    if start >= end:
        return
    intervals = coverage[name]
    if any(start < hi and lo < end for lo, hi in intervals):
        raise ValueError(f"PLE checkpoint has overlapping {name} rows")
    intervals.append((start, end))


def _validate_row_intervals(layer, intervals, *, broadcast=False):
    """Require checkpoint coverage, independently of Core's reload queue."""
    start, end = _row_bounds(layer, broadcast)
    for name, spans in intervals.items():
        covered = start
        for lo, hi in sorted(spans):
            if lo > covered:
                break
            covered = max(covered, hi)
        if covered < end:
            description = "row scales" if name == "weight_scale" else "embedding rows"
            raise ValueError(f"PLE checkpoint is missing {description}")


def _validate_row_coverage(layer, info):
    """Also protect direct Core reloads that bypass the NGram checkpoint scope."""
    indices = layer.shard_indices
    start, end = indices.org_vocab_start_index, indices.org_vocab_end_index
    intervals = {"weight": [], "weight_scale": []}
    for name, args in info.loaded_weights:
        if name not in intervals:
            continue
        checkpoint_start = args.arguments.get("checkpoint_start")
        if checkpoint_start is None:
            intervals[name].append((start, end))
        else:
            checkpoint_end = checkpoint_start + args.arguments["loaded_weight"].shape[0]
            intervals[name].append(
                (max(start, checkpoint_start), min(end, checkpoint_end))
            )
    _validate_row_intervals(layer, intervals)


def restore_pending_reload(model):
    """Discard failed staging tensors without copying into active storage."""
    for layer in model.modules():
        info = get_layerwise_info(layer)
        if info.kernel_tensors is not None:
            _place_kernel_tensors(layer, info)
            info.reset()
            LOADING_LAYERS.discard(layer)
        method = getattr(layer, "quant_method", None)
        if isinstance(method, Qwen4ExpPLEPerRowEmbeddingMethod):
            method._reload_owner = None
    if hasattr(model, "_original_do_torchao_reload"):
        model._do_torchao_reload = model._original_do_torchao_reload


def begin_ple_checkpoint(model):
    """Track first loads and reloads with the same checkpoint row contract."""
    for layer in model.modules():
        method = getattr(layer, "quant_method", None)
        if isinstance(method, Qwen4ExpPLEPerRowEmbeddingMethod):
            method._checkpoint_rows = {"weight": [], "weight_scale": []}
            method._checkpoint_touched = False
            staging = get_layerwise_info(layer).kernel_tensors is not None
            method._initial_checkpoint = (
                not staging and not method._checkpoint_weights_loaded
            )
            method._reload_owner = ref(model) if staging else None


def validate_ple_checkpoint(model):
    """Reject incomplete checkpoint rows before returning to the selected loader."""
    for layer in model.modules():
        method = getattr(layer, "quant_method", None)
        if not isinstance(method, Qwen4ExpPLEPerRowEmbeddingMethod):
            continue
        intervals = method._checkpoint_rows
        if method._initial_checkpoint or method._checkpoint_touched:
            _validate_row_intervals(layer, intervals)
            if get_layerwise_info(layer).kernel_tensors is None:
                # Direct loads and completed reloads expose the live tensors.
                method._validate_scales(layer)
                method._checkpoint_weights_loaded = True


def end_ple_checkpoint(model):
    for layer in model.modules():
        method = getattr(layer, "quant_method", None)
        if isinstance(method, Qwen4ExpPLEPerRowEmbeddingMethod):
            method._checkpoint_rows = None
            method._checkpoint_touched = False
            method._initial_checkpoint = False
            if get_layerwise_info(layer).kernel_tensors is None:
                method._reload_owner = None


def _compressed_tensors_embedding_method(
    quant_config, prefix, split_ngram_parts, *, infer_int8=False,
):
    if split_ngram_parts <= 0:
        raise ValueError("split_ngram_parts must be positive")
    linear = nn.Linear(1, 1, bias=False, device="meta")
    schemes = [
        quant_config.get_scheme_dict(linear, layer_name=f"{prefix}.shard_{index}")
        for index in range(split_ngram_parts)
    ]
    if all(scheme is None for scheme in schemes):
        return Qwen4ExpPLEUnquantizedEmbeddingMethod()
    scheme = schemes[0]
    if scheme is None or any(
        other is None
        or other.get("weights") != scheme.get("weights")
        or other.get("format") != scheme.get("format")
        for other in schemes[1:]
    ):
        raise ValueError("PLE shards must use the same weight scheme and format")
    weight_quant = scheme.get("weights")
    if (
        infer_int8
        and isinstance(weight_quant, QuantizationArgs)
        and weight_quant.type == "int"
        and weight_quant.num_bits == 8
    ):
        from vllm.models.qwen4_exp.common import ngram_embedding

        # A Linear catch-all is not evidence that the PLE table is quantized.
        # Resolve the serialized names without the Linear class fallback.
        probe = nn.Module()
        named = [
            quant_config.get_scheme_dict(probe, layer_name=f"{prefix}.shard_{index}")
            for index in range(split_ngram_parts)
        ]
        if all(item is None for item in named):
            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
        # PLE gathers rows. Only the stored weights and format matter here,
        # independently of any activation scheme for Linear or MoE layers.
        if (
            weight_quant.strategy != "channel"
            or weight_quant.dynamic
            or not weight_quant.symmetric
            or weight_quant.block_structure is not None
            or scheme.get("format") != "int-quantized"
            or any(
                item is None
                or item.get("weights") != weight_quant
                or item.get("format") != scheme["format"]
                for item in named
            )
        ):
            raise ValueError("INT8 PLE shards must use uniform channelwise INT8")
        per_row = getattr(
            ngram_embedding, "Qwen4ExpPLEPerRowEmbeddingMethod", Qwen4ExpPLEPerRowEmbeddingMethod
        )
        return per_row(torch.int8)
    if (
        isinstance(weight_quant, QuantizationArgs)
        and weight_quant.num_bits == 8
        and weight_quant.strategy == "channel"
        and not weight_quant.dynamic
        and weight_quant.symmetric
    ):
        if weight_quant.type == "float":
            return Qwen4ExpPLEChannelFp8EmbeddingMethod()
        if weight_quant.type == "int" and scheme.get("format") == "int-quantized":
            return Qwen4ExpPLEPerRowEmbeddingMethod(torch.int8)
    return None


def from_quant_config(
    quant_config: QuantizationConfig | None,
    prefix: str,
    embedding_dtype: str | None = None,
    *,
    split_ngram_parts: int = 512,
) -> Qwen4ExpPLEEmbeddingMethod:
    """Select the concrete PLE embedding format for a layer."""
    if embedding_dtype == "nvfp4":
        return Qwen4ExpPLENvFp4EmbeddingMethod()
    if embedding_dtype in ("float8_e4m3fn", "fp8_e4m3"):
        # Only proven channel-scaled tables override the explicit scalar dtype.
        if embedding_dtype == "fp8_e4m3" and isinstance(
            quant_config, CompressedTensorsConfig
        ):
            method = _compressed_tensors_embedding_method(
                quant_config, prefix, split_ngram_parts
            )
            if isinstance(method, Qwen4ExpPLEChannelFp8EmbeddingMethod):
                return method
        return Qwen4ExpPLEFp8EmbeddingMethod()
    if embedding_dtype == "int8":
        runtime = get_current_vllm_config_or_none()
        if (getattr(getattr(runtime, "engram_config", None), "cpu_offload", False)
                and isinstance(quant_config, CompressedTensorsConfig)):
            from ..quantization.qwen4_channel_int8 import Qwen4ChannelInt8Config
            from ..strict_preload.host_weights import is_exporting_host_weights

            # Strict IPC rebuilds UVA views only for the exact storage method.
            ipc = is_exporting_host_weights() or (
                runtime.load_config.load_format == "ipc_cache"
                and torch.get_default_device().type == "meta"
            )
            if ipc and isinstance(quant_config, Qwen4ChannelInt8Config):
                return quant_config.get_embedding_method(prefix, Qwen4ExpPLEEmbeddingMethod)
            from ..slimquant import SlimQuantConfig

            if type(quant_config) is SlimQuantConfig:
                method = None
                if quant_config.ngram_modules:
                    text = runtime.model_config.hf_text_config
                    if getattr(text, "split_ngram_parts", None) != split_ngram_parts:
                        raise ValueError("SlimQuant PLE shard count mismatch")
                    method = quant_config.get_embedding_method(prefix, Qwen4ExpPLEEmbeddingMethod)
                    if getattr(method, "storage_dtype", None) != torch.int8:
                        raise ValueError(f"Explicit INT8 PLE conflicts with SlimQuant shards for {prefix!r}")
                if ipc and method is not None:
                    # Core 0.36 has no per-row INT8 checkpoint class. Reuse
                    # the exact storage owner accepted by strict_preload.model.
                    if type(method) is not Qwen4ExpPLEPerRowEmbeddingMethod:
                        raise ValueError("SlimQuant IPC requires the pinned per-row INT8 PLE method")
                    return method
        return Qwen4ExpPLEPerRowEmbeddingMethod(torch.int8)
    if embedding_dtype is not None:
        raise ValueError(
            "ple_embedding_dtype must be 'nvfp4', 'float8_e4m3fn', 'fp8_e4m3' or 'int8', "
            f"got {embedding_dtype!r}"
        )
    if quant_config is None:
        return Qwen4ExpPLEUnquantizedEmbeddingMethod()
    get_embedding_method = getattr(quant_config, "get_embedding_method", None)
    custom_method = (
        get_embedding_method(prefix, Qwen4ExpPLEEmbeddingMethod)
        if callable(get_embedding_method)
        else None
    )
    if custom_method is not None:
        if not isinstance(custom_method, Qwen4ExpPLEEmbeddingMethod):
            raise TypeError(
                "Custom PLE quantization must return a "
                "Qwen4ExpPLEEmbeddingMethod instance"
            )
        return custom_method
    if isinstance(quant_config, ModelOptQuantConfigBase):
        if quant_config.is_layer_excluded(prefix):
            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
        if isinstance(quant_config, ModelOptMixedPrecisionConfig):
            quant_algo = quant_config._resolve_quant_algo(prefix)
            if quant_algo == "FP8":
                return Qwen4ExpPLEFp8EmbeddingMethod()
            if quant_algo == "NVFP4":
                return Qwen4ExpPLENvFp4EmbeddingMethod()
            if quant_algo is not None:
                raise ValueError(
                    f"Unsupported quant_algo {quant_algo!r} for the PLE embedding "
                    f"{prefix!r}; expected FP8 or NVFP4"
                )
            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
    if isinstance(quant_config, CompressedTensorsConfig):
        method = _compressed_tensors_embedding_method(
            quant_config, prefix, split_ngram_parts, infer_int8=True
        )
        if method is not None:
            return method
    if (
        isinstance(quant_config, INCConfig)
        and not quant_config.config_parser.resolve(None, prefix).quantized
    ):
        return Qwen4ExpPLEUnquantizedEmbeddingMethod()
    # Quark quantizes only Linear and MoE layers; PLE tables stay BF16.
    if isinstance(quant_config, QuarkConfig):
        return Qwen4ExpPLEUnquantizedEmbeddingMethod()
    if isinstance(quant_config, Fp8Config):
        ignored_layers = quant_config.ignored_layers
        if is_layer_skipped(
            prefix,
            ignored_layers,
            quant_config.packed_modules_mapping,
            match_mode=quant_config.ignored_layers_match_mode,
        ):
            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
        # PLE checkpoint shards form one runtime embedding parameter.
        shard_prefix = f"{prefix}.shard_"
        if any(name.startswith(shard_prefix) for name in ignored_layers):
            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
        if quant_config.is_checkpoint_fp8_serialized:
            return Qwen4ExpPLEFp8EmbeddingMethod()
        raise NotImplementedError(
            "Qwen4Exp PLE embedding only supports serialized FP8 checkpoints"
        )

    logger.warning(
        "Falling back to unquantized PLE embedding for %s with quantization config %s.",
        prefix,
        type(quant_config).__name__,
    )
    return Qwen4ExpPLEUnquantizedEmbeddingMethod()


def _torch_lookup(weight, scales, ids, output, start, end):
    """Gather only requested local rows, including through Core's UVA views."""
    if end <= start:
        output.zero_()
        return
    flat = ids.reshape(-1).long()
    owned = (flat >= start) & (flat < end)
    rows = torch.where(owned, flat - start, 0)
    # Gather bytes first so the backend does not need FP8 index_select.
    values = weight.view(torch.uint8).index_select(0, rows).view(weight.dtype).float()
    values.mul_(scales.index_select(0, rows).reshape(-1, 1))
    values.masked_fill_(~owned[:, None], 0)
    output.copy_(values.reshape_as(output))


class Qwen4ExpPLEPerRowEmbeddingMethod(Qwen4ExpPLEEmbeddingMethod):
    """Serialized INT8 or E4M3 rows with one scale per vocabulary entry."""

    # Dense transfers need global coverage in addition to the local ledger.
    broadcast_row_names = ("weight", "weight_scale")

    def __init__(self, storage_dtype: torch.dtype) -> None:
        if storage_dtype not in (torch.int8, torch.float8_e4m3fn):
            raise ValueError("Row-scaled PLE storage must be INT8 or E4M3")
        self.storage_dtype = storage_dtype
        self._use_custom_lookup = hcu_env.vllm_custom_ops_allowed()
        # Keep the shared config for post-load calls outside its context;
        # update_config replaces its load_config when switching loaders.
        self._vllm_config = get_current_vllm_config_or_none()
        self._checkpoint_weights_loaded = False
        self._reload_owner = None
        self._checkpoint_rows = None
        self._checkpoint_touched = False
        self._initial_checkpoint = False

    def record_checkpoint_rows(self, layer, name, checkpoint_start=None, rows=None):
        if self._checkpoint_rows is None or name not in self._checkpoint_rows:
            return
        # A table update is visible on every rank, including ranks that own
        # none of the supplied rows. Those ranks must reject missing shards.
        self._checkpoint_touched = True
        record_row_interval(self._checkpoint_rows, layer, name, checkpoint_start, rows)

    def create_weights(
        self,
        layer: Qwen4ExpPLEEmbedding,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size, params_dtype
        rows = sum(output_partition_sizes)
        loader = extra_weight_attrs["weight_loader"]
        data = layer.allocate_embedding_weight(rows, input_size_per_partition, self.storage_dtype)
        weight = ModelWeightParameter(
            data=data, input_dim=1, output_dim=0, weight_loader=loader,
        )
        self._register_table(layer, "weight", weight, data)
        scales = layer.allocate_embedding_weight(rows, 1, torch.float32)
        scales.fill_(torch.finfo(torch.float32).min)
        scale = ChannelQuantScaleParameter(data=scales, output_dim=0, weight_loader=loader)
        self._register_table(layer, "weight_scale", scale, scales)
        if scales.is_pinned():
            self._uva_weight_scale = get_accelerator_view_from_cpu_tensor(scales)

    @staticmethod
    def _register_table(layer, name, parameter, source):
        # Wrapping a Tensor in a Parameter drops its backing file attribute.
        # Core uses that attribute to restrict loads to the group leader.
        if hasattr(source, "shared_host_file"):
            layer.register_embedding_weight(name, parameter, source)
        else:
            layer.register_parameter(name, parameter)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        try:
            self._process_weights_after_loading(layer)
        except Exception:
            # Core materializes staging parameters before invoking this hook.
            # Restore their retained bindings as well as clearing the queue.
            owner = self._reload_owner() if self._reload_owner is not None else None
            restore_pending_reload(owner if owner is not None else layer)
            raise
        finally:
            self._reload_owner = None

    def _process_weights_after_loading(self, layer: nn.Module) -> None:
        info = get_layerwise_info(layer)
        if self._checkpoint_rows is not None:
            _validate_row_intervals(layer, self._checkpoint_rows)
        if info.kernel_tensors is not None or info.loaded_weights:
            _validate_row_coverage(layer, info)
        config = get_current_vllm_config_or_none()
        if config is None:
            config = self._vllm_config
        if (
            config is not None
            and config.load_config.load_format == "dummy"
            and not self._checkpoint_weights_loaded
            and not info.loaded_weights
            and info.kernel_tensors is None
        ):
            # An explicit checkpoint iterator can keep load_format="dummy".
            layer.weight_scale.fill_(1.0)
            return
        self._validate_scales(layer)
        if info.loaded_weights:
            # Only a successful checkpoint load ends the dummy initialization.
            self._checkpoint_weights_loaded = True

    @staticmethod
    def _validate_scales(layer):
        indices = layer.shard_indices
        rows = indices.org_vocab_end_index - indices.org_vocab_start_index
        scales = layer.weight_scale[:rows]
        if torch.any(~torch.isfinite(scales) | (scales <= 0)):
            raise ValueError(
                "Row-scaled PLE checkpoint has missing or invalid row scales"
            )

    def lookup_dtype(self, layer: nn.Module) -> torch.dtype:
        return layer.params_dtype

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        output = torch.empty(
            (*input_.shape, layer.embedding_dim),
            dtype=self.lookup_dtype(layer),
            device=input_.device,
        )
        if not self._use_custom_lookup:
            _torch_lookup(layer.weight, layer.weight_scale, input_, output, 0, layer.weight.shape[0])
            return output
        _lookup_scaled_ple_embedding_kernel[(input_.numel(),)](
            layer.weight,
            layer.weight_scale,
            input_,
            output,
            layer.embedding_dim,
            0,
            layer.weight.shape[0],
            BLOCK_D=triton.next_power_of_2(layer.embedding_dim),
        )
        return output

    def lookup_from_pinned(
        self,
        layer: Qwen4ExpPLEPinnedHostEmbedding,
        ids: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        if not self._use_custom_lookup:
            _torch_lookup(
                layer._uva_weight, self._uva_weight_scale, ids, output,
                layer.shard_indices.org_vocab_start_index,
                layer.shard_indices.org_vocab_end_index,
            )
            return
        _lookup_scaled_ple_embedding_kernel[(ids.numel(),)](
            layer._uva_weight,
            self._uva_weight_scale,
            ids,
            output,
            layer.embedding_dim,
            layer.shard_indices.org_vocab_start_index,
            layer.shard_indices.org_vocab_end_index,
            BLOCK_D=triton.next_power_of_2(layer.embedding_dim),
        )

    def dequantize(
        self,
        layer: nn.Module,
        embeddings: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        del layer
        return embeddings.to(output_dtype)


class Qwen4ExpPLEChannelFp8EmbeddingMethod(Qwen4ExpPLEPerRowEmbeddingMethod):
    """Compressed-tensors E4M3 PLE storage with per-channel scales."""

    def __init__(self) -> None:
        super().__init__(torch.float8_e4m3fn)


@triton.jit
def _lookup_scaled_ple_embedding_kernel(
    weight_ptr,
    scale_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim,
    vocab_start,
    vocab_end,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    idx = tl.load(ids_ptr + row).to(tl.int64)
    owned = (idx >= vocab_start) & (idx < vocab_end)
    local_idx = tl.where(owned, idx - vocab_start, 0)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    weight = tl.load(
        weight_ptr + local_idx * embedding_dim + offsets,
        mask=owned & mask,
        other=0.0,
    ).to(tl.float32)
    scale = tl.load(scale_ptr + local_idx, mask=owned, other=0).to(tl.float32)
    tl.store(output_ptr + row * embedding_dim + offsets, weight * scale, mask=mask)
