# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HYV4 Flash backbone using the public HYV4 checkpoint contract."""

from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
from typing import Any

import regex as re
import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.models.hy_v4.nvidia.model import HYV4DecoderLayer

from vllm.sequence import IntermediateTensors

from .configs import HYV4FlashConfig
from .core_model import (
    HYV4ForCausalLMWithFactories,
    HYV4ModelWithFactories,
)
from .core_moe import HYV4FlashFeedForward, HYV4FlashMoE, _check_quantization
from .fullgraph_runner import _admits_hisparse_graph
from .runtime import is_hcu_platform

_EXPERT_WEIGHT = re.compile(
    r"(.*\.experts)\.(?:(\d+)\.)?(gate_proj|up_proj|down_proj|gate_up_proj)"
    r"(\.weight(?:_scale(?:_inv)?|_packed|_shape)?|_scale(?:_inv)?|_packed)?"
)


def validate_runtime(vllm_config: VllmConfig) -> None:
    config = vllm_config.model_config.hf_text_config
    config.validate_flash_config()
    from .flash_static import validate_static

    validate_static(vllm_config)
    parallel = vllm_config.parallel_config
    from .deepep1536_runtime import requested, validate_config

    native_ll = requested(vllm_config.model_config)
    from .deepep_ht_runtime import requested as ht_requested, validate_config as validate_ht

    native_ht = ht_requested(vllm_config.model_config)
    from .pcp_runtime import enabled as pcp_enabled, require_core_contract

    pcp = pcp_enabled(vllm_config)
    if pcp:
        require_core_contract()
    if native_ht:
        validate_ht(vllm_config)
    if native_ll:
        validate_config(vllm_config)
    for field in (
        "data_parallel_size",
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
    ):
        if getattr(parallel, field) != 1 and not (native_ll or native_ht or pcp):
            raise ValueError(f"HYV4 Flash requires {field}=1; only TP+EP is supported")
    if parallel.enable_eplb or parallel.enable_dbo:
        raise ValueError("HYV4 Flash does not support EPLB or dual batch overlap")
    if not is_hcu_platform():
        from vllm.platforms import current_platform

        if not current_platform.is_cuda():
            raise NotImplementedError("HYV4 Flash requires NVIDIA CUDA or HCU")
    if vllm_config.model_config.dtype != torch.bfloat16:
        raise ValueError("HYV4 Flash requires bfloat16 compute")
    if not vllm_config.use_v2_model_runner:
        raise ValueError("HYV4 Flash requires the V2 model runner")
    hisparse = _admits_hisparse_graph(vllm_config)
    from .pd_runtime import experimental_pd_enabled

    experimental_pd = experimental_pd_enabled(vllm_config)
    if ((vllm_config.kv_transfer_config is not None and not hisparse and not experimental_pd)
            or vllm_config.lora_config is not None):
        raise ValueError("HYV4 Flash does not support KV transfer or LoRA")
    if vllm_config.attention_config.hisparse_config is not None and not hisparse:
        raise NotImplementedError(
            "Active Flash HiSparse runtime, including Graph and DFly, remains unqualified"
        )
    spec = vllm_config.speculative_config
    if spec is not None:
        method = getattr(spec, "method", None)
        if method != "dfly":
            raise NotImplementedError(
                "HYV4 Flash on the vLLM 0.33 plugin path does not support "
                f"speculative decoding (requested method={method!r})"
            )
        from .dfly_compat import validate_dfly_runtime

        validate_dfly_runtime(vllm_config)
    if vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16", "fp8_ds_mla"):
        raise ValueError("HYV4 Flash requires BF16 or fp8_ds_mla KV storage")
    if config.index_topk % 128 or config.index_topk < config.sliding_window:
        raise ValueError("index_topk must be 128-aligned and cover sliding_window")
    if config.engram_layer_ids and not config.enable_ihc:
        raise ValueError("Flash Engram requires the iHC residual stream")
    for field in ("num_attention_heads", "swa_num_attention_heads"):
        if getattr(config, field) % parallel.tensor_parallel_size:
            raise ValueError(f"{field} must be divisible by tensor_parallel_size")
    quantization = vllm_config.model_config.quantization
    expected = (
        None
        if vllm_config.quant_config is None
        else vllm_config.quant_config.get_name()
    )
    if quantization != expected or quantization not in (
        None,
        "fp8",
        "compressed-tensors",
    ):
        raise NotImplementedError(
            "Active Core033 Flash requires matching real Core FP8 or "
            "compressed-tensors configuration"
        )
    # Admission shares the actual model-local CT/W4A8 composition used by the
    # FFN/MoE constructors. Parsing a recipe is not kernel/model qualification.
    _check_quantization(config, vllm_config.quant_config)
    if hisparse and is_hcu_platform():
        # Core creates HiSparse runtime handles while constructing the attention layers.
        from hcu_adapter.kernels.hisparse import ensure_hisparse_ops

        ensure_hisparse_ops()


def _promote_fp8_scale(name, parameter, value, quant_config, *, parameters=None):
    """Promote only admitted BF16 quantized scales into actual FP32 storage.

    CT additionally requires the same-path quantized payload. Engram BF16 row
    scales, norm/sink, packed/shape metadata and other dtypes remain untouched.
    Core's own loaders continue to own scale layout and checkpoint sharding.
    """
    if (
        parameter.dtype != torch.float32
        or value.dtype != torch.bfloat16
        or ".engram_layer." in name
        or not name.endswith(
            (
                ".weight_scale",
                ".weight_scale_inv",
                ".w13_weight_scale",
                ".w2_weight_scale",
                ".w13_weight_scale_inv",
                ".w2_weight_scale_inv",
            )
        )
    ):
        return value
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from .quantization import validate_flash_quant_config

    if isinstance(quant_config, Fp8Config):
        if not quant_config.is_checkpoint_fp8_serialized:
            return value
        validate_flash_quant_config(
            dict(
                quant_method="fp8",
                activation_scheme=quant_config.activation_scheme,
                weight_block_size=quant_config.weight_block_size,
                store_dtype=quant_config.store_dtype,
            )
        )
        return value.float()
    if isinstance(quant_config, CompressedTensorsConfig):
        family = validate_flash_quant_config(quant_config.config)
        weight_name = name.removesuffix("_inv").removesuffix("_scale")
        weight = None if parameters is None else parameters.get(weight_name)
        allowed = (
            (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
            if family == "fp8"
            else (torch.int8,)
        )
        if weight is not None and weight.dtype in allowed:
            return value.float()
    return value


class HYV4FlashDecoderLayer(HYV4DecoderLayer):
    def __init__(
        self,
        config: HYV4FlashConfig,
        vllm_config: VllmConfig,
        cache_config=None,
        quant_config=None,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        from .attention import HYV4FlashAttention

        _check_quantization(config, quant_config)
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        self.enable_ihc = config.enable_ihc
        self.self_attn = HYV4FlashAttention(
            vllm_config,
            config,
            self.layer_idx,
            topk_indices_buffer,
            f"{prefix}.self_attn",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        dense = (config.mlp_layer_types or ())[self.layer_idx] == "dense"
        mlp_cls = HYV4FlashFeedForward if dense else HYV4FlashMoE
        self.mlp = mlp_cls(config, quant_config, f"{prefix}.mlp")
        self.block_type = "feedforward" if dense else "moe"
        from .flash_ihc_backend import make_flash_hc_layer

        self.hc_attn_layer = make_flash_hc_layer(
            config, self.layer_idx, prefix=f"{prefix}.hc_attn_layer"
        )
        self.hc_mlp_layer = make_flash_hc_layer(
            config, self.layer_idx, prefix=f"{prefix}.hc_mlp_layer"
        )



    def _forward_ihc(self, positions, hidden_states):
        from .boundary import bridge
        hc=self.hc_mlp_layer
        pre=hc.hc_pre
        norm=self.post_attention_layernorm
        if not (self.hc_attn_layer.enable_ihc and hc.enable_ihc
                and self.hc_attn_layer.hc_post.hpc_op is None
                and pre.hpc_op is None and self.config.hidden_size==3072
                and self.config.hc_mult==4 and hidden_states.is_cuda
                and hidden_states.dtype==torch.bfloat16 and norm.weight.dtype==torch.bfloat16
                and norm.pass_weight and norm.variance_size_override is None
                and getattr(getattr(norm,'_forward_method',None),'__name__','')=='forward_native'
                and pre.hc_fn.weight.dtype==torch.float32
                and pre.hc_fn.weight.is_contiguous() and not torch.is_grad_enabled()):
            return super()._forward_ihc(positions,hidden_states)
        x=self.hc_attn_layer.prepare_input(hidden_states)
        reduced, gates, residual=self.hc_attn_layer.pre(x)
        out=self.self_attn(positions=positions,hidden_states=self.input_layernorm(reduced))
        state, next_gates, next_residual=bridge(out.contiguous(),residual.contiguous(),
             gates.contiguous(),pre.hc_fn.weight,pre.hc_scale,pre.hc_base,norm.weight,
             pre.magnitude,pre.hc_eps,pre.layernorm_epsilon,norm.variance_epsilon)
        return hc.post(self.mlp(state),next_residual,next_gates),None

# The pinned Core HYV4 backbone is not compile-decorated. Own this
# token-axis contract here so PIECEWISE is real compilation, not a
# graph-mode flag on an eager model. M-RoPE keeps its channel axis fixed.
@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "lookback_token_ids": 0,
    },
)
class HYV4FlashModel(HYV4ModelWithFactories):
    decoder_layer_cls = HYV4FlashDecoderLayer

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        from .flash_static import placement_for

        # The target loader receives backbone-relative checkpoint names, even
        # under the VL wrapper. DFly has its own model and loader.
        self._flash_expert_rows: dict[str, tuple[int, ...]] = {}
        for layer in self.layers:
            if getattr(layer, "block_type", None) != "moe":
                continue
            row = placement_for(vllm_config, layer.layer_idx)
            if row is not None:
                self._flash_expert_rows[f"layers.{layer.layer_idx}.mlp.experts"] = row
        self.dfly_enabled = (
            vllm_config.speculative_config is not None
            and vllm_config.speculative_config.method == "dfly"
        )
        self.loaded_parts: dict[str, set[Any]] = {}
        self.engram_hash = None
        self.engram_ep_slots = 0
        ep_head = None
        options = vllm_config.additional_config or {}
        if "hyv4_flash_engram_ep8" in options or "hyv4_flash_engram_ep16" in options:
            if options.get("hyv4_flash_engram_ep8", False) is not False:
                from .engram_ep8 import ep8_options as shard_options, prepare_rows

                ranks = 8
            else:
                from .engram_ep16 import ep16_options as shard_options, prepare_rows

                ranks = 16
            self.engram_ep_slots = shard_options(vllm_config)
            if self.engram_ep_slots:
                from vllm.distributed import get_ep_group

                ep = get_ep_group()
                if ep.world_size != ranks or len(self.config.engram_layer_ids or ()) != 4:
                    raise ValueError(f"Flash Engram requires four tables and an EP{ranks} group")
                ep_head = ep.rank_in_group * (16 // ranks)
                self._prepare_ep_rows = prepare_rows
        if self.config.engram_layer_ids:
            from .engram import FlashEngram, FlashNgramHashState

            self.engram_hash = FlashNgramHashState(
                self.config, dummy=vllm_config.load_config.load_format == "dummy"
            )
            self.engram_hash.bind_attention_owner(
                self.layers[0].self_attn.mla_attn, vllm_config
            )
            for layer_id in self.config.engram_layer_ids:
                self.layers[layer_id - 1].engram_layer = FlashEngram(
                    vllm_config,
                    self.engram_hash.layout,
                    layer_id,
                    f"{prefix}.layers.{layer_id - 1}.engram_layer",
                    ep_head=ep_head,
                )
        self.token_lookback_depth = (
            self.config.engram_max_ngram_size - 1 if self.engram_hash is not None else 0
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Keep -1 in the runner batch for forced rejection; only embedding
        # lookup gets safe ids, as in the pinned public target implementation.
        if self.dfly_enabled:
            input_ids = input_ids.clamp_min(0)
        return super().embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.engram_hash is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        if intermediate_tensors is not None:
            raise ValueError("Flash Engram does not support pipeline intermediates")
        if input_ids is None:
            raise ValueError("Flash Engram requires original input token IDs")
        hidden = (
            inputs_embeds
            if inputs_embeds is not None
            else self.embed_input_ids(input_ids)
        )
        hashes = input_ids.new_empty(
            (
                len(self.config.engram_layer_ids),
                input_ids.numel(),
                self.engram_hash.offsets.shape[1],
            ),
            dtype=torch.int32,
        )
        self.engram_hash.prepare_hashes_with_output(
            input_ids,
            lookback_token_ids,
            self.layers[0].self_attn.mla_attn.layer_name,
            hashes,
        )
        hash_indices = {
            layer_id - 1: index
            for index, layer_id in enumerate(self.config.engram_layer_ids)
        }
        ep_rows = None
        if self.engram_ep_slots:
            embeddings = [
                self.layers[i - 1].engram_layer.multi_head_embedding
                for i in self.config.engram_layer_ids
            ]
            ep_rows = self._prepare_ep_rows(hashes, embeddings, self.engram_ep_slots)
        for index, layer in enumerate(self.layers):
            if index in hash_indices:
                hidden = layer.hc_attn_layer.prepare_input(hidden)
                h = hash_indices[index]
                if ep_rows is None:
                    hidden = layer.engram_layer(hidden, hashes[h])
                else:
                    hidden = layer.engram_layer(hidden, hashes[h], ep_rows[h])
            hidden, _ = layer(positions, hidden, None)
        return self.norm(self.hc_head(hidden))

    def _record_part(self, name: str, part: Any) -> None:
        parts = self.loaded_parts.setdefault(name, set())
        if part in parts or (None in parts) or (part is None and parts):
            raise ValueError(f"Duplicate Flash checkpoint weight or shard: {name}")
        parts.add(part)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        import os
        from contextlib import ExitStack

        with ExitStack() as cleanup:
            mixed = os.getenv("HCU_HY41_MIXED_CHANNEL") == "1"
            host_maps = {} if mixed and os.getenv("HY41_CPU_EXPERT_MAP") == "1" else None
            return self._load_flash_weights(weights, host_maps, cleanup, mixed)

    def _load_flash_weights(self, weights, host_maps, cleanup, mixed):
        parameters = dict(self.named_parameters())
        loaded: set[str] = set()
        placements = getattr(self, "_flash_expert_rows", {})
        for name, value in weights:
            engram = re.fullmatch(r"layers\.(\d+)\.engram_layer\.(.+)", name)
            if engram is not None:
                assert self.engram_hash is not None
                layer, leaf = engram.groups()
                if int(layer) + 1 not in (self.config.engram_layer_ids or ()):
                    raise ValueError(f"Undeclared Engram checkpoint weight: {name}")
                if leaf == "lookup_table":
                    self._record_part(name, None)
                    self.engram_hash.load_lookup(value)
                    continue
                if leaf in (
                    "multi_head_embedding.embedding.weight",
                    "multi_head_embedding.embedding.weight_scale_inv",
                ):
                    self._record_part(name, None)
                    embedding = self.layers[
                        int(layer)
                    ].engram_layer.multi_head_embedding
                    embedding.load_weight(leaf.rsplit(".", 1)[1], value)
                    loaded.add(name)
                    continue
            expert = _EXPERT_WEIGHT.fullmatch(name)
            if expert:
                prefix, expert_id, projection, suffix = expert.groups()
                shards = {
                    "gate_proj": ("w1",),
                    "up_proj": ("w3",),
                    "down_proj": ("w2",),
                    "gate_up_proj": ("w1", "w3"),
                }[projection]
                suffix = (suffix or "").removeprefix(".weight")
                param_name = "w2_weight" if projection == "down_proj" else "w13_weight"
                target = f"{prefix}.routed_experts.{param_name}{suffix}"
                if target not in parameters:
                    raise ValueError(f"Unknown Flash expert weight: {name}")
                parameter = parameters[target]
                placement = placements.get(prefix)
                if host_maps is not None and prefix not in host_maps:
                    if self.config.num_experts != 512:
                        raise ValueError("CPU expert lookup requires fixed EP8 placement")
                    manager = self.get_submodule(prefix + ".routed_experts").expert_map_manager
                    device_map = manager.expert_map
                    if device_map is None or device_map.numel() != 512:
                        raise ValueError("missing 512-entry EP8 map")
                    # Preserve the original device tensor and restore it even on error.
                    host_map = device_map.detach().cpu()
                    ids = (host_map >= 0).nonzero().flatten()
                    if ids.numel() != 64 or host_map[ids].tolist() != list(range(64)):
                        raise ValueError("unexpected EP8 local indexing")
                    cleanup.callback(setattr, manager, "_expert_map", device_map)
                    manager._expert_map = host_map
                    if placement is None:
                        host_maps[prefix] = ids.tolist()
                    else:
                        # Physical CE layout is still linear. Read corresponding logical checkpoint entries.
                        own=set(ids.tolist())
                        logical=sorted((j for j,physical in enumerate(placement) if physical in own),key=placement.__getitem__)
                        assert len(logical)==64 and [placement[j] for j in logical]==ids.tolist()
                        host_maps[prefix]=logical
                if mixed and expert_id is None and suffix == "_packed":
                    if value.dtype != torch.int32 or tuple(value.shape) != (
                        512,
                        1536 * len(shards),
                        192,
                    ):
                        raise ValueError(f"Invalid expert packing {name} {value.shape}")
                    if placement is not None and host_maps is None:
                        raise ValueError("D8 placement requires a CPU map during checkpoint loading")
                    routed = self.get_submodule(prefix + ".routed_experts")
                    emap = routed.expert_map_manager.expert_map
                    if emap is None:
                        raise ValueError("missing EP map")
                    local = (emap >= 0).nonzero().flatten()
                    if local.numel() != 64 or not torch.equal(
                        emap[local].long(), torch.arange(64, device=local.device)
                    ):
                        raise ValueError("expected 64 contiguous experts per EP rank")
                    shape_name = f"{prefix}.routed_experts.{param_name}_shape"
                    param = parameters[shape_name]
                    if tuple(param.shape) != (64, 2):
                        raise ValueError(str(param.shape))
                    dims = torch.tensor([1536, 1536], dtype=torch.int64, device="cpu")
                    for ix in local.tolist():
                        for part in shards:
                            ok = param.weight_loader(
                                param,
                                dims,
                                shape_name,
                                shard_id=part,
                                expert_id=ix,
                                return_success=True,
                            )
                            if not ok:
                                raise ValueError((shape_name, part, ix))
                            self._record_part(shape_name, (ix, part))
                    loaded.add(shape_name)
                if expert_id is None:
                    # Shape metadata is [experts, 2], unlike rank-3 payloads
                    # and channel scales. Preserve each expert's size pair.
                    expected_ndim = 2 if suffix == "_shape" else 3
                    if (
                        value.ndim != expected_ndim
                        or value.shape[0] != self.config.num_experts
                        or (suffix == "_shape" and value.shape[-1] != 2)
                    ):
                        raise ValueError(
                            f"Invalid packed expert shape for {name}: {value.shape}"
                        )
                    expert_ids = (
                        host_maps[prefix]
                        if host_maps is not None
                        else list(range(self.config.num_experts))
                    )
                else:
                    expert_ids = [int(expert_id)]
                for index in expert_ids:
                    if not 0 <= index < self.config.num_experts:
                        raise ValueError(f"Expert index out of range: {name}")
                    # Packed checkpoint tensors are indexed by logical ID.
                    # Core's EP owner check and our shard audit use physical IDs.
                    tensor = value[index] if expert_id is None else value
                    physical_id = index if placement is None else placement[index]
                    if suffix == "_shape":
                        if len(shards) != 1:
                            raise ValueError(
                                "Fused gate/up weight_shape is not supported"
                            )
                        pieces = (tensor,)
                    else:
                        pieces = tensor.chunk(len(shards), dim=-2)
                    for shard, piece in zip(shards, pieces):
                        piece = _promote_fp8_scale(
                            target,
                            parameter,
                            piece,
                            self.quant_config,
                            parameters=parameters,
                        )
                        success = parameter.weight_loader(
                            parameter,
                            piece,
                            target,
                            shard_id=shard,
                            expert_id=physical_id,
                            return_success=True,
                        )
                        if success:
                            self._record_part(target, (physical_id, shard))
                            loaded.add(target)
                continue
            if name.endswith((".hc_fn", ".hc_head_fn")):
                name += ".weight"
            name = name.replace(".gate.e_score_correction_bias", ".expert_bias")
            name = name.replace(".router.gate.", ".gate.")
            if ".engram_layer.lookup_per_head_norms." in name:
                prefix, suffix = name.split(".lookup_per_head_norms.")
                head, leaf = suffix.split(".", 1)
                embedding = self.get_submodule(prefix).multi_head_embedding
                if not head.isdigit() or not 0 <= int(head) < embedding.n_hash_cols:
                    raise ValueError(f"Invalid Engram hash head weight: {name}")
                if not embedding.head_start <= int(head) < embedding.head_end:
                    continue
                local_head = int(head) - embedding.head_start
                name = f"{prefix}.lookup_per_head_norms.{local_head}.{leaf}"
            if name not in parameters:
                raise ValueError(f"Unknown Flash checkpoint weight: {name}")
            parameter = parameters[name]
            weight_shard = getattr(value, "shard_id", None)
            self._record_part(name, weight_shard)
            loader: Any = getattr(parameter, "weight_loader", default_weight_loader)
            value = _promote_fp8_scale(
                name, parameter, value, self.quant_config, parameters=parameters
            )
            if weight_shard is None:
                loader(parameter, value)
            else:
                loader(parameter, value, weight_shard)
            loaded.add(name)
        return loaded

    def verify_loaded_parts(self) -> None:
        for layer_id in self.config.engram_layer_ids or ():
            prefix = f"layers.{layer_id - 1}.engram_layer."
            required = {
                prefix + "lookup_table",
                prefix + "multi_head_embedding.embedding.weight",
            }
            embedding = self.layers[layer_id - 1].engram_layer.multi_head_embedding
            if embedding.fp8:
                required.add(prefix + "multi_head_embedding.embedding.weight_scale_inv")
            missing = required - self.loaded_parts.keys()
            if missing:
                raise ValueError(
                    f"Missing Engram checkpoint weights: {sorted(missing)}"
                )
        for name, parts in self.loaded_parts.items():
            if None in parts:
                continue
            module_name, _, leaf = name.rpartition(".")
            module = self.get_submodule(module_name)
            expected: set[Any]
            if leaf.startswith(("w13_weight", "w2_weight")):
                expert_map = module.expert_map_manager.expert_map
                local_ids = (
                    range(self.config.num_experts)
                    if expert_map is None
                    else (expert_map >= 0).nonzero().flatten().tolist()
                )
                shards = ("w1", "w3") if leaf.startswith("w13_") else ("w2",)
                expected = {(i, s) for i in local_ids for s in shards}
            else:
                expected = set(range(len(module.output_sizes)))
            if parts != expected:
                raise ValueError(f"Incomplete Flash checkpoint shards: {name}")


class HYV4FlashForCausalLM(HYV4ForCausalLMWithFactories):
    model_cls = HYV4FlashModel
    supports_lora = False  # type: ignore[assignment]
    supports_pp = False  # type: ignore[assignment]
    requires_raw_input_tokens = True
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".mlp.gate_proj": (".mlp.gate_up_proj", 0),
            ".mlp.up_proj": (".mlp.gate_up_proj", 1),
            ".shared_experts.gate_proj": (".shared_experts.gate_up_proj", 0),
            ".shared_experts.up_proj": (".shared_experts.gate_up_proj", 1),
        },
        orig_to_new_substr={".compressed_indexer.": ".indexer."},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        validate_runtime(vllm_config)
        scope = nullcontext()
        if (_admits_hisparse_graph(vllm_config)
                and not vllm_config.model_config.is_submodel_config):
            from .hisparse_planner_compat import hisparse_residency_scope

            scope = hisparse_residency_scope(vllm_config)
        with scope:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.token_lookback_depth = self.model.token_lookback_depth
        self._weight_loading_depth = 0
        self._seen_weights: set[str] = set()
        self._loaded_weights: set[str] = set()
        self._load_config = vllm_config.load_config

    @staticmethod
    def get_model_state_cls():
        from .model_state import HYV4FlashModelState

        return HYV4FlashModelState

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
    ):
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
        )

    @contextmanager
    def weight_loading_session(self):
        """Audit the complete stream, including interleaved VL tower weights."""
        outermost = self._weight_loading_depth == 0
        if outermost:
            self.model.loaded_parts.clear()
            self._seen_weights.clear()
            self._loaded_weights.clear()
        self._weight_loading_depth += 1
        try:
            yield
            if outermost:
                from vllm.model_executor.model_loader.default_loader import (
                    DefaultModelLoader,
                )

                # Quantized Core tracking and observed-shard checks can miss
                # whole learned tensors, including leaves not named "weight".
                required = {
                    name
                    for name, _ in self.named_parameters()
                    if name.endswith(
                        (
                            ".weight",
                            ".w13_weight",
                            ".w2_weight",
                            ".w13_weight_packed",
                            ".w2_weight_packed",
                            ".w13_weight_scale",
                            ".w2_weight_scale",
                            ".w13_weight_scale_inv",
                            ".w2_weight_scale_inv",
                            ".w13_weight_shape",
                            ".w2_weight_shape",
                            ".expert_bias",
                            ".intra_group_ape",
                            ".bias",
                            ".unified_pre_gamma",
                            ".hc_scale",
                            ".hc_base",
                            ".hc_head_base",
                            ".hc_head_scale",
                            ".learnable_sink_param",
                        )
                    )
                    or ".unified_per_hc_scales." in name
                }
                missing = required - self._loaded_weights
                if missing:
                    raise ValueError(
                        f"Missing Flash checkpoint weights: {sorted(missing)}"
                    )
                DefaultModelLoader(self._load_config).track_weights_loading(
                    self, self._loaded_weights.copy(), quantized=True
                )
                self.model.verify_loaded_parts()
                from vllm.model_executor.layers.linear import UnquantizedLinearMethod
                packed_layers=0
                with torch.no_grad():
                    for layer in self.model.layers:
                        att=layer.self_attn
                        if not getattr(att,'_d8_kernels',False):continue
                        q,kv=att.q_a_proj,att.kv_a_proj_with_mqa
                        if (type(q.quant_method) is type(kv.quant_method) is UnquantizedLinearMethod
                              and q.bias is None and kv.bias is None and q.weight.is_cuda
                              and q.weight.shape==(1024,3072) and kv.weight.shape==(576,3072)
                              and q.weight.dtype==kv.weight.dtype==torch.bfloat16
                              and q.weight.device==kv.weight.device):
                            att._d8_qkv=torch.cat((q.weight,kv.weight),dim=0)
                            packed_layers+=1
                print('D8_QKV_INPUT_PACK',packed_layers,flush=True)
                from .bind80 import bind as bind80
                bind80(self.model.layers)
                for layer_id in self.model.config.engram_layer_ids or ():
                    self.model.layers[layer_id-1].engram_layer.prepare_decode()
                print("D8_ENGRAM_PACK",sum(bool(getattr(self.model.layers[j-1].engram_layer,'_packed',False)) for j in self.model.config.engram_layer_ids or ()),flush=True)
        finally:
            self._weight_loading_depth -= 1
            if outermost:
                self._seen_weights.clear()
                self._loaded_weights.clear()

    def _target_weights(self, weights):
        for name, value in weights:
            if name in self._seen_weights:
                raise ValueError(f"Duplicate Flash checkpoint weight: {name}")
            self._seen_weights.add(name)
            engram = re.fullmatch(
                r"model\.layers\.(\d+)\.(engram|engram_layer)\.(.+)", name
            )
            if engram is not None:
                layer_number, prefix, leaf = engram.groups()
                layer_id = int(layer_number) + (prefix == "engram_layer")
                if layer_id not in (self.config.engram_layer_ids or ()):
                    raise ValueError(f"Undeclared Engram checkpoint weight: {name}")
                name = f"model.layers.{layer_id - 1}.engram_layer.{leaf}"
            skip = False
            if name.startswith("model.layers."):
                layer = name.removeprefix("model.layers.").split(".", 1)[0]
                first = self.config.num_hidden_layers
                if layer.isdigit() and first <= int(layer) < (
                    first + self.config.num_nextn_predict_layers
                ):
                    continue
            for prefix, count in (
                ("model.mtp_layers.", self.config.num_nextn_predict_layers),
                (
                    "model.dfly_layers.",
                    getattr(self.config, "dfly_num_hidden_layers", 0),
                ),
            ):
                if name.startswith(prefix):
                    local = name[len(prefix) :]
                    layer = local.removeprefix("layers.").split(".", 1)[0]
                    declared = count > 0 and layer.isdigit() and 0 <= int(layer) < count
                    if prefix == "model.dfly_layers." and count > 0:
                        if getattr(self.config, "dfly_has_own_lm_head", False):
                            declared |= local.startswith(("lm_head.", "logit_correction."))
                        declared |= local.startswith(
                            (
                                "mtp_fusion.",
                                "hidden_correction.",
                                "final_norm.",
                                "norm.",
                                "embed_tokens.",
                                "confidence_head.",
                            )
                        )
                    if not declared:
                        raise ValueError(f"Undeclared auxiliary Flash weight: {name}")
                    skip = True
                    break
            if not skip:
                yield name, value

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        with self.weight_loading_session():
            loaded = AutoWeightsLoader(self).load_weights(
                self._target_weights(weights), mapper=self.hf_to_vllm_mapper
            )
            self._loaded_weights.update(loaded)
            return loaded
