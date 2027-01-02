# SPDX-License-Identifier: Apache-2.0
"""GLM5Next channel FP8 MoE for the BW1100 DeepEP LL P/D profiles."""
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from .ct_text import TextTowerExclusions
from .dsv4_channel_fp8 import is_channel_scheme
from .dsv41_channel_fp8 import _field, _is_hcu

NAME = "hcu_glm5next_pd_channel_fp8"


class Glm5NextPDConfig(TextTowerExclusions, CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return NAME

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if not _is_hcu() or user_quant not in (None, "compressed-tensors", NAME):
            return None
        if _field(hf_config, "model_type") not in ("glm5_next", "glm5_next_mtp"):
            return None
        text = _field(hf_config, "text_config") or hf_config
        if (_field(text, "n_routed_experts") != 288
                or _field(text, "hidden_size") != 4096
                or _field(text, "moe_intermediate_size") != 2048
                or _field(text, "qk_rope_head_dim") != 0
                or _field(text, "kv_lora_rank") != 512):
            return None
        if not isinstance(hf_quant_cfg, dict) or hf_quant_cfg.get("quant_method") != "compressed-tensors":
            return None
        groups = hf_quant_cfg.get("config_groups")
        if isinstance(groups, dict) and any(
            isinstance(g, dict) and is_channel_scheme(g, hf_quant_cfg.get("format"))
            for g in groups.values()
        ):
            return NAME
        return None

    def get_quant_method(self, layer, prefix):
        from vllm.config import get_current_vllm_config
        from ..glm_pd_profile import pd_role
        from ..moe.int8_experts import _device_architecture

        cfg = get_current_vllm_config()
        role = pd_role(cfg)
        if role is None or _device_architecture() != "gfx938":
            return super().get_quant_method(layer, prefix)
        if not isinstance(layer, RoutedExperts):
            method = super().get_quant_method(layer, prefix)
            from .channel_fp8_linear import channel_fp8_linear
            return channel_fp8_linear(self, layer, prefix, method, require_channel=False)
        expected = (1, 1, 8, 8) if role == "kv_producer" else (1, 8, 8, 1)
        moe = layer.moe_config
        p = moe.moe_parallel_config
        if not (moe.moe_backend == "deep_gemm" and p.use_ep
                and p.all2all_backend == "deepep_low_latency"
                and (p.tp_size, p.dp_size, p.ep_size, p.pcp_size) == expected
                and moe.num_logical_experts == 288 and not p.enable_eplb):
            return super().get_quant_method(layer, prefix)
        self._add_fused_moe_to_target_scheme_map()
        schemes = [
            self.get_scheme_dict(layer, f"{prefix}.{i}.{proj}")
            for i in range(moe.num_logical_experts)
            for proj in (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name)
        ]
        if not all(is_channel_scheme(s, self.quant_format) for s in schemes):
            return super().get_quant_method(layer, prefix)
        if any(s != schemes[0] for s in schemes[1:]) or any(
            x is not None for x in (self.kv_cache_scheme, self.transform_config, self.online_quantization_config)
        ):
            raise ValueError("GLM5Next requires uniform untransformed channel FP8 experts")
        # Only the admitted PCP8 producer uses a per-rank LL buffer.
        from copy import copy
        sched = cfg.scheduler_config
        if (moe.max_num_tokens == 16384 and sched.max_num_seqs == 32
                and cfg.model_config.enforce_eager and p.pcp_size == 8):
            moe = copy(moe)
            # Bound per-call LL scratch. The full batch is processed by apply below.
            moe.max_num_tokens = 512
        return Glm5NextLLMethod(
            schemes[0]["weights"], schemes[0]["input_activations"], moe, prefix
        )

from . import channel_fp8_moe as channel


def _mapped_masked(layer):
    import torch
    from ..moe import channel_fp8_runtime as runtime
    w1, w2 = layer.w13_weight, layer.w2_weight
    s1, s2 = layer.w13_weight_scale, layer.w2_weight_scale
    tensors = (w1, w2, s1, s2)
    rank = w1.ndim
    if (rank not in (6, 7) or w1.device.type != "cuda"
            or w1.device.index != torch.cuda.current_device()
            or any(t.device != w1.device or not t.is_contiguous() for t in tensors)
            or any(t.dtype != torch.float8_e4m3fn for t in (w1, w2))
            or tuple(w1.shape) != runtime._physical_shape(36, 4096, 4096, rank)
            or tuple(w2.shape) != runtime._physical_shape(36, 4096, 2048, rank)
            or any(t.dtype != torch.float32 or tuple(t.shape) != (36, 4096)
                   for t in (s1, s2))):
        raise ValueError("Invalid mapped GLM5Next LL Channel-FP8 shard")
    return runtime.ChannelFP8PackedWeights(
        *tensors, "masked", (36, 4096, 2048, 4096),
        tuple(runtime._witness(t) for t in tensors),
    )


class Glm5NextLLMethod(channel.HcuDSV41ChannelFP8MoEMethod):
    supports_pre_processed_weights = True

    def process_weights_after_loading(self, layer):
        from vllm.model_executor.utils import is_weights_pre_processed
        if self._backend_mode != "ll":
            raise ValueError("GLM5Next PD requires DeepEP LL")
        if not is_weights_pre_processed() or self._packed is not None:
            return super().process_weights_after_loading(layer)
        # Restore process-local communication state without repacking IPC tensors.
        packed = _mapped_masked(layer)
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        prepare = channel.make_channel_prepare(
            self.moe, self.moe_quant_config, layer._expert_routing_tables(),
            config=self._config,
        )
        if not isinstance(prepare, channel.HcuChannelFP8LLPrepareAndFinalize):
            raise ValueError("Expected GLM5Next DeepEP LL prepare")
        capacity = prepare.max_num_tokens_per_rank()
        count = prepare.num_dispatchers()
        if capacity <= 0 or count <= 0:
            raise ValueError("Invalid GLM5Next DeepEP capacities")
        experts = self.experts_cls(
            self.moe, self.moe_quant_config, max_num_tokens=capacity,
            num_dispatchers=count,
        )
        experts.packed = packed
        packed.validate(layer.w13_weight, layer.w2_weight,
                        layer.w13_weight_scale, layer.w2_weight_scale)
        self.moe_kernel = channel.mk.FusedMoEKernel(prepare, experts)
        self._packed = packed


    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        import torch
        apply = super().apply
        cap = self.moe.max_num_tokens
        if self.moe.moe_parallel_config.pcp_size != 8 or x.shape[0] <= cap:
            return apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        if self.moe.moe_parallel_config.pcp_size != 8 or cap != 512:
            raise RuntimeError("Unexpected GLM DeepEP LL configuration")
        if not (x.shape[0] == topk_weights.shape[0] == topk_ids.shape[0]):
            raise ValueError("Inconsistent GLM router batch")
        # PCP uses equal padded batches; keep one full shared-expert invocation.
        out = torch.empty_like(x)
        for start in range(0, x.shape[0], cap):
            part = slice(start, start + cap)
            y = apply(layer, x[part], topk_weights[part], topk_ids[part],
                      shared_experts if start == 0 else None,
                      shared_experts_input if start == 0 else None)
            if not isinstance(y, torch.Tensor) or y.shape != out[part].shape:
                raise RuntimeError("GLM LL needs a finalized per-token tensor")
            out[part].copy_(y)
        return out
