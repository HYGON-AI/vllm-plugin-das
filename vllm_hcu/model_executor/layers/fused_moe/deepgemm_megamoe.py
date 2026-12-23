# SPDX-License-Identifier: Apache-2.0
"""Standard deepgemm.mega adapter; backend/layout selection belongs to DeepGEMM.

Channel-FP8 at PCP1 (including DeepSeek-V4 and DSpark) uses the DeepGEMM
MegaMoE extension for decode and unsplit serving. Dedicated prefill and
PCP continue to use the standalone adapter where supported.
"""
from __future__ import annotations

import inspect
import math
import torch

from vllm.config import get_current_vllm_config
from vllm.distributed import get_ep_group, get_tp_group
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm_hcu.runtime_compat.weight_offload import weight_offloading_enabled


def _clamp_after_silu(moe) -> bool:
    activation = getattr(moe, "activation", "silu")
    return str(getattr(activation, "value", activation)).lower() in ("swiglustep", "swiglu_step")


def activation_clamp(moe, layer):
    """Resolve both explicit limits and the intrinsic SWIGLUSTEP activation."""
    limit = getattr(layer, "swiglu_limit", None)
    if limit is None:
        limit = getattr(moe, "swiglu_limit", None)
    if limit is None and _clamp_after_silu(moe):
        limit = 7.0
    return float("inf") if limit is None else float(limit)


def _require_mega_api(*, clamp_after_silu=False) -> None:
    """Check the selected worker dependency before allocating expert weights."""
    hint = (
        "--moe-backend deep_gemm_mega_moe for Channel-FP8 requires deepgemm.mega. "
        "Install a compatible HCU DeepGEMM wheel built with the MegaMoE extension "
        "on each worker. The standalone megamoe package alone is insufficient."
    )
    try:
        from deepgemm import mega
    except (ImportError, OSError) as exc:
        raise RuntimeError(hint) from exc
    for name in ("transform_weights_for_mega_moe", "get_symm_buffer_for_mega_moe",
                 "mega_moe_preprocess", "fp8_mega_moe"):
        if not callable(getattr(mega, name, None)):
            raise RuntimeError(f"{hint} Missing callable deepgemm.mega.{name}.")
    if clamp_after_silu:
        # Old wheels clamp the input to SiLU. Passing the same scalar limit
        # cannot reproduce SWIGLUSTEP at FP8 quantization boundaries.
        try:
            param = inspect.signature(mega.fp8_mega_moe).parameters.get("clamp_after_silu")
        except (TypeError, ValueError):
            param = None
        if param is None or param.kind not in (
            inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD
        ):
            raise RuntimeError(
                "SWIGLUSTEP requires a DeepGEMM W8A8 pair32 decode wheel with "
                "fp8_mega_moe(clamp_after_silu=True). Use --moe-backend deep_gemm "
                "when that capability is unavailable."
            )


def select_method(layer, quant_config, moe):
    """Select Channel-FP8 by its quantization contract, never by model name."""
    if quant_config is None or quant_config.get_name() not in (
        "compressed-tensors", "slimquant_compressed_tensors_marlin",
    ):
        return None
    # Keep dedicated prefill instances on the standalone adapter's normal
    # kernel even with PCP=1. The decode adapter has no force_normal option.
    config = get_current_vllm_config()
    transfer = getattr(config, "kv_transfer_config", None)
    if moe.pcp_size > 1 or getattr(transfer, "kv_role", None) == "kv_producer":
        return None
    from vllm.model_executor.layers.quantization.compressed_tensors.utils import should_ignore_layer
    if should_ignore_layer(layer.layer_name, ignore=quant_config.ignore,
                          fused_mapping=quant_config.packed_modules_mapping, use_fnmatch=True):
        raise ValueError("deepgemm.mega requires quantized expert projections")
    from vllm_hcu.model_executor.layers.fused_moe.megamoe_quant import channel_fp8_weights

    weights = channel_fp8_weights(layer, quant_config, moe)
    # Packed weights and scales outlive parameter storage transitions.
    if weight_offloading_enabled(config):
        raise ValueError("deepgemm.mega does not support model weight offloading")
    if getattr(config.model_config, "enable_sleep_mode", False):
        raise ValueError("deepgemm.mega does not support sleep mode")
    parallel = config.parallel_config
    # A single symmetric buffer is shared by all layers. Core also schedules
    # microbatches for --ubatch-size > 1 with --enable-dbo unset.
    if (not parallel.enable_expert_parallel or parallel.enable_eplb
            or parallel.enable_dbo or getattr(parallel, "use_ubatching", False)):
        raise ValueError("deepgemm.mega requires EP and currently rejects EPLB/DBO and ubatching")
    if moe.has_bias or moe.is_lora_enabled or moe.is_sequence_parallel:
        raise ValueError("deepgemm.mega does not support bias, LoRA or sequence parallelism")
    if moe.in_dtype != torch.bfloat16 or moe.skip_final_all_reduce:
        raise ValueError("deepgemm.mega requires BF16 inputs and finalized routed output")
    if getattr(layer, "apply_router_weight_on_input", False):
        raise ValueError("deepgemm.mega applies routing weights after GEMM2")
    if layer.expert_map_manager.num_fused_shared_experts:
        raise ValueError("Shared experts must remain outside the routed-expert kernel")
    activation = str(getattr(moe.activation, "value", moe.activation)).lower()
    if activation not in ("silu", "swiglu", "swiglustep", "swiglu_step"):
        raise ValueError(f"deepgemm.mega does not support activation {activation}")
    # fp8_mega_moe accepts a clamp but cannot apply SwiGLU alpha or beta.
    for parameter in ("swiglu_alpha", "swiglu_beta"):
        if (
            getattr(layer, parameter, None) is not None
            or getattr(moe, parameter, None) is not None
        ):
            raise ValueError(
                f"deepgemm.mega does not support parameterized SwiGLU ({parameter})"
            )
    post_silu = _clamp_after_silu(moe)
    _require_mega_api(clamp_after_silu=post_silu)
    if post_silu:
        # DeepGEMM also supports other pair32 shapes with pre-SiLU clamping.
        # Mirror the narrower fp8_mega_moe gate before packing or IPC setup.
        shape = (moe.experts_per_token, moe.hidden_dim, moe.intermediate_size_per_partition)
        if shape != (8, 4096, 1536):
            raise ValueError(
                "DeepGEMM clamp_after_silu requires (topk, hidden, intermediate) "
                f"= (8, 4096, 1536), got {shape}"
            )
    return DeepGemmMegaMoEMethod(moe, weights)


def release_buffers():
    """Release standard MegaMoE buffers before distributed worker teardown."""
    try:
        ep, tp = get_ep_group(), get_tp_group()
    except AssertionError:
        return
    for group, name in ((tp, "_hcu_deepgemm_mega_gathers"),
                        (ep, "_hcu_deepgemm_mega_buffers")):
        cache = getattr(group, name, {})
        # Keep failed and unvisited entries reachable for coordinated retry.
        # Never advance to EP teardown after a failed TP close.
        for key, value in list(cache.items()):
            if name.endswith("gathers"):
                value.close()
            else:
                value.destroy()
            del cache[key]


class DeepGemmMegaMoEMethod(FusedMoEMethodBase):
    hcu_owns_dispatch = True
    hcu_output_is_reduced = True

    def __init__(self, moe, weight_quant):
        super().__init__(moe)
        self.weight_quant = weight_quant
        self.block_quant = False
        self.static_input_scales = False
        self.weight_block_size = None
        self._buffer = self._gather = None

    @property
    def topk_indices_dtype(self):
        return torch.int64

    def maybe_roundup_sizes(self, hidden_size, intermediate_size_per_partition,
                           act_dtype, moe_parallel_config):
        return hidden_size, intermediate_size_per_partition

    def create_weights(self, layer, num_experts, hidden_size,
                       intermediate_size_per_partition, params_dtype, **attrs):
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import CompressedTensorsW8A8Fp8MoEMethod
        CompressedTensorsW8A8Fp8MoEMethod.create_weights(
            self, layer, num_experts, hidden_size, intermediate_size_per_partition,
            params_dtype, **attrs)

    def get_fused_moe_quant_config(self, layer):
        from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
        return FusedMoEQuantConfig.make(
            torch.float8_e4m3fn, w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
            per_act_token_quant=True, per_out_ch_quant=True,
            gemm1_clamp_limit=(None if math.isinf(activation_clamp(self.moe, layer))
                              else activation_clamp(self.moe, layer)))

    @torch.inference_mode()
    def process_weights_after_loading(self, layer):
        from deepgemm import mega
        ep, tp = get_ep_group(), get_tp_group()
        experts = int(self.moe.num_experts)
        hidden, intermediate = int(self.moe.hidden_dim), int(self.moe.intermediate_size_per_partition)
        if experts % ep.world_size:
            raise ValueError("deepgemm.mega requires evenly partitioned experts")
        cache = getattr(ep, "_hcu_deepgemm_mega_buffers", None)
        if not cache:
            # IPC handles cannot be opened across hosts. Check the EP group
            # once before replacing any canonical weights with packed storage.
            from vllm.distributed.parallel_state import in_the_same_node_as

            if not all(in_the_same_node_as(ep.cpu_group, source_rank=0)):
                raise ValueError("deepgemm.mega IPC requires all EP ranks on a single node")
        expert_map = getattr(layer, "expert_map", None)
        if expert_map is not None:
            count = experts // ep.world_size
            expected = torch.full((experts,), -1, dtype=expert_map.dtype, device="cpu")
            first = ep.rank_in_group * count
            expected[first:first + count] = torch.arange(
                count, dtype=expert_map.dtype, device="cpu"
            )
            if not torch.equal(expert_map[:experts].cpu(), expected):
                raise ValueError("deepgemm.mega requires contiguous physical expert IDs")
        if (layer.w13_weight.ndim, layer.w2_weight.ndim) != (3, 3):
            raise ValueError("MegaMoE weight preparation requires canonical [E,N,K] weights")
        if layer.w13_weight.dtype != torch.float8_e4m3fn or layer.w2_weight.dtype != torch.float8_e4m3fn:
            raise ValueError("deepgemm.mega requires E4M3FN expert weights")
        self._capacity = math.ceil(int(self.moe.max_num_tokens) / tp.world_size)
        # Packing precedes buffer creation and also runs on cache hits. Give
        # DeepGEMM the same per-rank capacity for both layout decisions.
        set_capacity = getattr(mega, "set_megamoe_w8a8_decode_opt_max_tokens", None)
        if callable(set_capacity):
            set_capacity(self._capacity)
        packed = mega.transform_weights_for_mega_moe(
            (layer.w13_weight, layer.w13_weight_scale.reshape(-1, 2 * intermediate).float().contiguous()),
            (layer.w2_weight, layer.w2_weight_scale.reshape(-1, hidden).float().contiguous()))
        # A decode-capable buffer alone does not guarantee pair32. DeepGEMM
        # can otherwise route W6 weights through its unified pre-SiLU kernel.
        if _clamp_after_silu(self.moe) and not all(w.ndim == 7 for w, _ in packed):
            raise RuntimeError("SWIGLUSTEP requires DeepGEMM W8A8 pair32 decode weights")
        if cache is None:
            cache = ep._hcu_deepgemm_mega_buffers = {}
        key = (layer.w13_weight.device, experts, self.moe.experts_per_token,
               hidden, intermediate, self._capacity)
        if key not in cache:
            cache[key] = mega.get_symm_buffer_for_mega_moe(
                ep.cpu_group, experts, self._capacity, self.moe.experts_per_token,
                hidden, intermediate, use_fp8_dispatch=True, activation="swiglu",
                peer_memory_mode="ipc")
        buffer = cache[key]
        if _clamp_after_silu(self.moe) and not getattr(buffer, "decode", False):
            raise RuntimeError("SWIGLUSTEP requires DeepGEMM W8A8 pair32 decode buffers")
        # Core restores the original Parameters after layerwise reload. Keep
        # the exact layout, including interleaved pair32 axes and W6 scales.
        # A cached tuple here would instead pin temporary reload allocations.
        layer.w13_weight.data, layer.w2_weight.data = packed[0][0], packed[1][0]
        layer.w13_weight_scale.data = packed[0][1].view_as(layer.w13_weight_scale)
        layer.w2_weight_scale.data = packed[1][1].view_as(layer.w2_weight_scale)
        # RoutedExperts initializes the metadata from the restored Parameters.
        self.moe_quant_config = None
        self._buffer = buffer
        self._tp_size, self._tp_rank = tp.world_size, tp.rank_in_group
        if self._tp_size > 1:
            from vllm_hcu.distributed.device_communicators.ipc_all_gather import IpcAllGather
            gathers = getattr(tp, "_hcu_deepgemm_mega_gathers", None)
            if gathers is None:
                gathers = tp._hcu_deepgemm_mega_gathers = {}
            if key not in gathers:
                gathers[key] = IpcAllGather(tp.cpu_group, layer.w13_weight.device,
                                            self._capacity * hidden * 2)
            self._gather = gathers[key]

    def apply(self, layer, x, topk_weights, topk_ids,
              shared_experts=None, shared_experts_input=None):
        from deepgemm import mega
        if self._buffer is None:
            raise RuntimeError("MegaMoE weights and buffers must be initialized before capture")
        if x.ndim != 2 or x.dtype != torch.bfloat16:
            raise ValueError("deepgemm.mega requires BF16 [tokens,hidden] inputs")
        rows = x.shape[0]
        if topk_ids.shape != topk_weights.shape or topk_ids.shape != (rows, self.moe.experts_per_token):
            raise ValueError("Routing tensors must match [tokens,topk]")
        local_rows = math.ceil(rows / self._tp_size)
        if local_rows > self._capacity:
            raise ValueError("MoE batch exceeds its initialized source-token capacity")
        if x.shape[1] != self.moe.hidden_dim:
            raise ValueError("MegaMoE input width must match the initialized hidden dimension")
        if not (x.device == topk_ids.device == topk_weights.device == self._buffer.topk_idx.device):
            raise ValueError("MegaMoE inputs and routing must reside on the local buffer device")
        if topk_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("MegaMoE expert IDs must be int32 or int64")
        if topk_weights.dtype not in (torch.bfloat16, torch.float32, torch.float16):
            raise ValueError("MegaMoE routing weights must be BF16, FP32 or FP16")
        start = min(self._tp_rank * local_rows, rows)
        stop = min(start + local_rows, rows)
        valid = stop - start
        # The HIP preprocess ABI takes raw pointers, no strides. Only pack
        # this rank's slice. The uint4 loads require 16-byte alignment, even
        # for imported storage with a zero logical offset.
        local_x = x[start:stop].contiguous()
        if local_x.data_ptr() % 16:
            local_x = local_x.clone()
        indices = topk_ids[start:stop].contiguous()
        scores = topk_weights[start:stop]
        if scores.dtype == torch.float16:
            scores = scores.float()
        output = torch.empty((local_rows, x.shape[1]), dtype=x.dtype, device=x.device)
        # Decode publishes actual source counts; unused capacity is never read.
        # The original unified flow can inspect capacity rows, so clear its tail.
        # Older unified-only wheels predate the decode attribute.
        if not getattr(self._buffer, "decode", False):
            self._buffer.topk_idx[valid:].fill_(-1)
            self._buffer.topk_weights[valid:].zero_()
        mega.mega_moe_preprocess(local_x, indices, scores.contiguous(), self._buffer, valid)
        l1 = (layer.w13_weight, layer.w13_weight_scale.flatten(1))
        l2 = (layer.w2_weight, layer.w2_weight_scale.flatten(1))
        mega.fp8_mega_moe(output[:valid], l1, l2, self._buffer,
                          activation_clamp=activation_clamp(self.moe, layer),
                          fast_math=True, tokens_all_ranks=-1,
                          **({"clamp_after_silu": True} if _clamp_after_silu(self.moe) else {}))
        if valid < local_rows:
            output[valid:].zero_()
        if self._gather is not None:
            output = self._gather.gather([output], [local_rows] * self._tp_size)[0]
        return output[:rows]
