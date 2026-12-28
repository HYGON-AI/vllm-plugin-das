# SPDX-License-Identifier: Apache-2.0
"""Single-node V4 Flash DSpark. Preserve Core's speculator and KV ownership."""
from copy import copy
from functools import cache, partial
from types import MethodType

import torch
from hcu_adapter.bridges import vllm_flashmla_decode, vllm_mhc
from hcu_adapter.kernels.mla_decode_io_triton import try_mask_copy
from vllm.config import get_current_vllm_config, set_current_vllm_config
from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonFP8ScaledMMLinearKernel
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    scaled_mm_kernel,
    triton_scaled_mm,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8DynamicTokenSym
from vllm.models.deepseek_v4.amd import dspark, rocm
from vllm.models.deepseek_v4.amd import model as core

from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention

from .. import dsv4_decode as scope
from .. import wo_a_layout
from ..environment import WO_A_TOKEN_MAJOR_SWITCH, _flag, optional_custom_ops_allowed
from ..hy4_constructor import bind_constructor
from ..quantization.channel_fp8_moe import create_channel_fp8_moe_method
from .dsv4_attention import _Indexer, _forward_mqa, _prefill
from .dsv4_prefill import (
    CompressedTensorsConfig, RoutedExperts, V4Gate, _expert_quant_args, _projection_scheme,
    _quant_prefixes, _SplitProjection,
)


def _draft_checkpoint_prefix(prefix, config):
    # DSpark uses the first stage for the context combiner. Decoder
    # constructors are numbered after the target, unlike load_weights.
    if prefix == "model.main_proj" or prefix.endswith(".model.main_proj"):
        return "mtp.0.main_proj"
    _, marker, tail = prefix.rpartition("model.layers.")
    index, _, suffix = tail.partition(".")
    if not marker or not index.isdecimal() or not suffix:
        raise ValueError(f"Unexpected DSpark layer prefix: {prefix}")
    stage = int(index) - config.num_hidden_layers
    if not 0 <= stage < (getattr(config, "n_mtp_layers", None) or 3):
        raise ValueError(f"Unexpected DSpark stage for {prefix}")
    return f"mtp.{stage}.{suffix}"


def _draft_linear_config(quant, layer, prefix, checkpoint):
    # Import after CompressedTensorsConfig to avoid Core's transform import cycle.
    from vllm.model_executor.layers.quantization.compressed_tensors.transform.linear import (
        get_layer_partition_names,
    )

    names = _quant_prefixes(prefix, checkpoint)
    if checkpoint.endswith(".shared_experts.down_proj"):
        raw = checkpoint.removesuffix("down_proj") + "w2"
        names += (raw, f"model.{raw}")

    # A match on a fused name also applies to each shard. Resolve each shard
    # separately so a broad regex cannot hide an override on just one weight.
    partitions = [get_layer_partition_names(name, quant.packed_modules_mapping)
                  for name in names]
    schemes = [
        _projection_scheme(quant, layer, tuple(dict.fromkeys(names + shards)))[1]
        for shards in zip(*partitions, strict=True)
    ]
    if any(scheme != schemes[0] for scheme in schemes[1:]):
        raise ValueError(f"Different DSpark quantization schemes for shards of {prefix}")

    # Keep the real constructor prefix for Core's transform and kernel setup.
    # A second lookup in the original map could select a different rule.
    local = copy(quant)
    local.ignore = []
    local.target_scheme_map = {} if schemes[0] is None else {prefix: schemes[0]}
    return local


def _method(self, layer, prefix, *, draft=False):
    checkpoint = None
    quant = self
    if draft and isinstance(layer, (LinearBase, RoutedExperts)):
        if isinstance(layer, RoutedExperts) and not prefix.endswith(".ffn.experts"):
            raise ValueError(f"Unexpected DSpark expert prefix: {prefix}")
        spec = get_current_vllm_config().speculative_config
        checkpoint = _draft_checkpoint_prefix(prefix, spec.draft_model_config.hf_config)
        if isinstance(layer, LinearBase):
            quant = _draft_linear_config(self, layer, prefix, checkpoint)
    if not isinstance(layer, RoutedExperts):
        return CompressedTensorsConfig.get_quant_method(quant, layer, prefix)
    cfg = get_current_vllm_config()
    w, a = _expert_quant_args(self, layer, prefix, checkpoint=checkpoint)
    if scope.use_auto(cfg):
        from ..moe.dsv4_auto import V4AutoMethod
        return V4AutoMethod(w, a, layer.moe_config, prefix, draft=draft,
                            extra=cfg.additional_config)
    return create_channel_fp8_moe_method(w, a, layer.moe_config, prefix)


def _config(cfg, *, draft=False):
    if draft and scope.dsv4_prefill.is_active():
        from ..pcp_dspark_draft import draft_config

        scope.dsv4_prefill.check_health()
        # Keep attention replicated. Only the experts share the target EP group.
        cfg = draft_config(cfg)
        cfg.additional_config.pop("dsv4_all2all_backend", None)
        if (cfg.speculative_config.target_parallel_config.prefill_context_parallel_size != 8
                or cfg.kernel_config.moe_backend != "deep_gemm"
                or cfg.speculative_config.num_speculative_tokens != 5):
            raise ValueError("Expected a PCP8 DeepGEMM DSpark 5 draft")
    else:
        scope.check_health()
        scope.validate(cfg)
    if not isinstance(cfg.quant_config, CompressedTensorsConfig):
        raise ValueError("Expected a compressed-tensors DSpark checkpoint")
    local = copy(cfg)
    local.quant_config = copy(cfg.quant_config)
    if draft:
        # DSpark stacks the same projection pairs as the target in load_weights.
        local.quant_config.packed_modules_mapping = {
            **cfg.quant_config.packed_modules_mapping,
            **core.DeepseekV4ForCausalLM.packed_modules_mapping,
        }
        local.quant_config.target_scheme_map = {
            k: v.copy() for k, v in cfg.quant_config.target_scheme_map.items()
        }
    local.quant_config.get_quant_method = MethodType(partial(_method, draft=draft), local.quant_config)
    return local


def _weights(weights):
    for name, tensor in weights:
        if name.endswith(".scale"):
            name = name.removesuffix(".scale") + ".weight_scale"
        yield name, tensor


@cache
def _provider():
    if vllm_flashmla_decode.selected_mode() == "native":
        vllm_flashmla_decode._require_dispatch_healthy()
        return vllm_flashmla_decode._native_provider()
    return None


def _decode(*, out, **kwargs):
    # Core's dense FlashMLA path already computes C4 global slots and supplies
    # C128 and SWA counts. The DTK binding returns a tensor instead of out=.
    vllm_flashmla_decode._require_dispatch_healthy()
    result, lse = _provider()[0](**kwargs)
    if not try_mask_copy(result[:, 0], out[:, 0], kwargs["topk_length"],
                         kwargs["extra_topk_length"]):
        raise RuntimeError("Unexpected V4 FlashMLA output layout")
    return out, lse


def _compressor_mm(x, weight_t, *, out_dtype):
    # The two C4 projections on Core's auxiliary streams are NT. Keep
    # HCA (N=1024) and larger graph sizes on Core's preferred backend.
    if (out_dtype == torch.float32 and x.dtype == weight_t.dtype == torch.bfloat16
            and 0 < x.size(0) <= 16 and x.size(1) == 4096
            and weight_t.size(1) in (512, 2048) and x.is_cuda
            and x.is_contiguous() and weight_t.T.is_contiguous()
            and torch.cuda.get_device_properties(x.device).gcnArchName.startswith("gfx938")):
        from hcu_adapter.kernels.gemm import cublaslt_gemm_nt

        out = x.new_empty((x.size(0), weight_t.size(1)), dtype=torch.float32)
        cublaslt_gemm_nt(x, weight_t.T, out)
        return out
    return torch.mm(x, weight_t, out_dtype=out_dtype)


class _CompressorOps:
    """Local binding for the two torch.mm calls in Core's ROCm fork/join."""

    mm = staticmethod(_compressor_mm)

    def __getattr__(self, name):
        return getattr(torch, name)


def _allow_wo_a_layout(transfer):
    if not optional_custom_ops_allowed():
        return False
    # The offline benchmark can opt in without changing real KV handoffs.
    if transfer is None:
        return _flag(WO_A_TOKEN_MAJOR_SWITCH, default=True)
    return (
        transfer.kv_connector == "DecodeBenchConnector"
        and transfer.kv_connector_module_path is None
        and _flag(WO_A_TOKEN_MAJOR_SWITCH, default=False)
    )


class DecodeAttention(rocm.DeepseekV4ROCMAiterMLAAttention):
    _prepare_and_attn = bind_constructor(
        rocm.DeepseekV4ROCMAiterMLAAttention._prepare_and_attn,
        {"torch": _CompressorOps()})

    _dense = bind_constructor(DeepseekV4FlashMLAAttention._forward_decode,
                              {"flash_mla_with_kvcache": _decode})

    def _forward_decode(self, q, positions, kv_cache, swa_metadata, attn_metadata,
                        swa_only, output, adaptive_splits):
        provider = _provider()
        if (not provider or adaptive_splits or q.shape[1:] != (64, 512)
                or self.kv_cache_dtype != "fp8_ds_mla"
                or not torch.cuda.get_device_properties(q.device).gcnArchName.startswith("gfx938")):
            return super()._forward_decode(q, positions, kv_cache, swa_metadata, attn_metadata,
                                           swa_only, output, adaptive_splits)
        # Core creates/resets these fields per step but leaves them empty
        # on ROCm. Reuse its per-type lifetime with DTK's plan factory.
        # C4 layers select different slots but the same number of keys
        # (min(compressed length, 512)) for each valid token. C128 and
        # SWA use the lengths from Core. No slot indices are cached.
        field = "tile_sched_swaonly" if swa_only else f"tile_sched_c{self.compress_ratio}a"
        if getattr(swa_metadata, field) is None:
            setattr(swa_metadata, field, provider[1]()[0])
        self._dense(q, kv_cache, swa_metadata, attn_metadata, swa_only, output)
        return 0

    _forward_prefill = bind_constructor(
        rocm.DeepseekV4ROCMAiterMLAAttention._forward_prefill,
        {"rocm_sparse_attn_prefill": _prefill})

    def _get_indexer_cls(self, vllm_config):
        return _Indexer

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        device = self.q_norm.weight.device
        self.forward_mqa = MethodType(_forward_mqa(device), self)
        # Core has already applied inverse RoPE. Reuse the extension's
        # BLAS parity check and token-major BMM for this BF16 layout only.
        self._direct_wo_a = (
            _allow_wo_a_layout(get_current_vllm_config().kv_transfer_config)
            and (self.n_local_heads, self.head_dim, self.n_local_groups,
                 self.o_lora_rank) == (64, 512, 8, 1024)
            and device.type == "cuda"
            and torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx938")
            and wo_a_layout.qualify_wo_a_layout(device)
        )
        if self._direct_wo_a:
            core.logger.info_once("V4 Flash decode token-major WO_A admitted")

    def _o_proj(self, o, positions):
        if (self._direct_wo_a and self._wo_a_fp8_weight is None
                and self._wo_b_scale is None and o.ndim == 3
                and 0 < o.shape[0] <= 48 and o.shape[1:] == (64, 512)
                and o.dtype == torch.bfloat16 and o.is_cuda and o.is_contiguous()
                and not torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")):
            z = wo_a_layout._project(
                wo_a_layout.native._get_cached_wo_a_bf16, self.wo_a, o)
            return self.wo_b(z)
        return super()._o_proj(o, positions)


class DecodeMoE(core.DeepseekV4MoE):
    __init__ = bind_constructor(core.DeepseekV4MoE.__init__, {"GateLinear": V4Gate})


_init_decoder = bind_constructor(core.DeepseekV4DecoderLayer.__init__, {
    "DeepseekV4ROCMAiterMLAAttention": DecodeAttention,
    "DeepseekV4MoE": DecodeMoE,
})


class _DecodeLaunch:
    """Keep Core's layout checks, allocation and kernel. Only tune the launch."""

    def __getitem__(self, grid):
        return partial(scaled_mm_kernel[grid], num_warps=1, num_stages=1)


_decode_mm = bind_constructor(triton_scaled_mm, {"scaled_mm_kernel": _DecodeLaunch()})


class _DecodeFP8(TritonFP8ScaledMMLinearKernel):
    """Reuse Core's scaled MM with smaller tiles on gfx938 decode shapes."""

    narrow_block_k = 256

    def apply_scaled_mm(self, *, A, B, out_dtype, As, Bs, bias, output_shape):
        m, k = A.shape
        n = B.shape[1]
        if (0 < m <= 16 and A.dtype == B.dtype == torch.float8_e4m3fn
                and out_dtype == torch.bfloat16 and bias is None
                and (n, k) in {(1536, 4096), (32768, 1024), (4096, 8192),
                               (8192, 1024), (4096, 4096), (4096, 2048)}):
            # Narrow M has little reuse; keep enough N tiles for all CUs.
            # Wider K tiles pay off only on the four longer reductions.
            bn, bk = (32, 256) if k == 1024 else (16, self.narrow_block_k)
            return _decode_mm(
                A, B, As.contiguous(), Bs.contiguous(), out_dtype,
                block_size_m=16, block_size_n=bn, block_size_k=bk,
                use_heuristic=False,
            ).view(*output_shape)
        return super().apply_scaled_mm(A=A, B=B, As=As, Bs=Bs, out_dtype=out_dtype,
                                       bias=bias, output_shape=output_shape)


def _tune_linears(decoder):
    if not torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.startswith("gfx938"):
        return
    cfg = get_current_vllm_config()
    block_k = cfg.additional_config.get("dsv4_decode_block_k", 256) if scope.use_auto(cfg) else 256
    count = 0
    for layer in decoder.modules():
        scheme = getattr(layer, "scheme", None)
        kernel = getattr(scheme, "fp8_linear", None)
        if (type(kernel) is TritonFP8ScaledMMLinearKernel
                and kernel.config.activation_quant_key == kFp8DynamicTokenSym):
            scheme.fp8_linear = _DecodeFP8(kernel.config, kernel.layer_param_names)
            scheme.fp8_linear.narrow_block_k = block_k
            count += 1
    if count:
        core.logger.info_once("V4 Flash gfx938 small-batch FP8 tiles: %d projections, narrow K tile %d",
                              count, block_k)


class Decoder(core.DeepseekV4DecoderLayer):
    def __init__(self, *args, **kwargs):
        _init_decoder(self, *args, **kwargs)
        _tune_linears(self)
        # Adapter's auto split applies only to delayed pre (V4.1). V4
        # uses plain pre and fused post + pre, both exposing n_splits.
        mode = vllm_mhc.selected_mode()
        if mode == "aiter" and (self.hc_mult, self.hidden_size) == (4, 4096):
            choice = vllm_mhc.selected_split_k(mode)
            splits = 32 if choice == "auto" else int(choice)
            if splits > 1:
                self.mhc_pre = _SplitProjection(self.mhc_pre, splits)
                self.mhc_fused_post_pre = _SplitProjection(self.mhc_fused_post_pre, splits)


class Backbone(core.DeepseekV4Model):
    __init__ = bind_constructor(core.DeepseekV4Model.__init__, {"DeepseekV4DecoderLayer": Decoder})


class HcuV4DecodeForCausalLM(core.DeepseekV4ForCausalLM):
    model_cls = Backbone

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=_config(vllm_config), prefix=prefix)

    def load_weights(self, weights):
        return super().load_weights(_weights(weights))


class Draft(dspark.DSparkDeepseekV4Model):
    __init__ = bind_constructor(dspark.DSparkDeepseekV4Model.__init__,
                                {"DeepseekV4DecoderLayer": Decoder})


_init_draft = bind_constructor(dspark.DSparkDeepseekV4ForCausalLM.__init__,
                               {"DSparkDeepseekV4Model": Draft})


class HcuV4DraftForCausalLM(dspark.DSparkDeepseekV4ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        local = _config(vllm_config, draft=True)
        # Core draft layer construction also reads the active configuration.
        with set_current_vllm_config(local):
            _init_draft(self, vllm_config=local, prefix=prefix)
        self._pcp_prefill = scope.dsv4_prefill.is_active() and optional_custom_ops_allowed()

    def get_pcp_context_projector(self, config):
        """Use the runner's compact sampling hook for pure PCP8 prefill."""
        from vllm.model_executor.layers.linear import ReplicatedLinear

        if (not self._pcp_prefill or not scope.dsv4_prefill.requires_pcp_worker(config)
                or not isinstance(self.model.main_proj, ReplicatedLinear)):
            return None
        # A dynamic per-token scale and RMSNorm depend only on the current
        # row. Project before restoring token order, never across tokens.
        scheme = getattr(self.model.main_proj, "scheme", None)
        kernel = getattr(scheme, "fp8_linear", None)
        if (type(kernel) is not TritonFP8ScaledMMLinearKernel
                or kernel.config.activation_quant_key != kFp8DynamicTokenSym):
            return None
        return self._project_pcp_context

    def _project_pcp_context(self, aux_hidden_states):
        core.logger.info_once("V4 Flash DSpark: projecting local PCP context before gather")
        return self.combine_hidden_states(torch.cat(aux_hidden_states, dim=-1))

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self, context_states, context_positions, context_slot_mappings=None,
    ):
        # Core creates a dummy [tokens, heads, 512] query for each draft
        # layer. The FP8 SWA cache can be populated by the KV-only op.
        insert = getattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert", None)
        kv_only = self._pcp_prefill and callable(insert)
        if context_slot_mappings is None and scope.dsv4_prefill.is_active():
            # Before binding, kv_cache is an empty placeholder. Use the
            # dtype from the SWA spec. Core handles every layer if any
            # cache cannot use KV-only insertion.
            if not kv_only or any(layer.attn.swa_cache_layer.dtype != torch.uint8
                                  for layer in self.model.layers):
                return self._profile_core_context_kv(context_states)
        if not kv_only or context_slot_mappings is None:
            return super().precompute_and_store_context_kv(
                context_states, context_positions, context_slot_mappings)
        layers = self.model.layers
        if len(context_slot_mappings) != len(layers):
            raise ValueError("Expected one DSpark context slot mapping per draft layer")
        if any(slots is not None and layer.attn.swa_cache_layer.kv_cache.dtype != torch.uint8
               for layer, slots in zip(layers, context_slot_mappings)):
            return super().precompute_and_store_context_kv(
                context_states, context_positions, context_slot_mappings)
        core.logger.info_once("V4 Flash DSpark: inserting context KV without dummy queries")
        for layer, slots in zip(layers, context_slot_mappings):
            attn = layer.attn
            qr_kv, _ = attn.fused_wqa_wkv(context_states)
            kv = attn.kv_norm(qr_kv[..., attn.q_lora_rank:])
            # Core reserves projection workspace even for a profile-only layer.
            if slots is None:
                continue
            swa = attn.swa_cache_layer
            insert(kv.contiguous(), swa.kv_cache, slots, context_positions,
                   attn.rotary_emb.cos_sin_cache, swa.block_size, None, False)

    def _profile_core_context_kv(self, context_states):
        # Core skips _insert_context_kv without slots. Model the live Q
        # buffers alongside each projection without touching cache pages.
        for layer in self.model.layers:
            attn = layer.attn
            qr_kv, _ = attn.fused_wqa_wkv(context_states)
            kv = attn.kv_norm(qr_kv[..., attn.q_lora_rank:])
            dummy_q = kv.new_empty((len(kv), attn.n_local_heads, attn.head_dim))
            # The packed FP8 op returns a padded Q while dummy_q is live.
            # Plain BF16 rewrites Q in place; per-tensor FP8 has its own Q.
            dtype = attn.swa_cache_layer.dtype
            if dtype == torch.uint8:
                out_q = kv.new_empty((len(kv), attn.padded_heads, attn.head_dim))
            elif dtype == torch.bfloat16:
                out_q = dummy_q
            else:
                out_q = kv.new_empty(dummy_q.shape, dtype=torch.float8_e4m3fn)
            core.logger.info_once("V4 Flash DSpark: profiled Core Q input %s, output %s (%s)",
                                  tuple(dummy_q.shape), tuple(out_q.shape), out_q.dtype)
            del out_q, dummy_q

    def load_weights(self, weights):
        return super().load_weights(_weights(weights))
