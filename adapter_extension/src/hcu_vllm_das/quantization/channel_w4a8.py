# SPDX-License-Identifier: Apache-2.0
"""Channel INT4 experts with a backend selected by the public MoE config.

Core 0.36's packed W4A8 INT8 oracle is CPU-only. Keep packed weights
for explicit DeepGEMM or eligible local AITER. Otherwise expand once for
the upstream INT8 backend.
"""
import torch
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_int8 import (  # noqa: E501
    CompressedTensorsW8A8Int8MoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
    find_matched_target,
    should_ignore_layer,
)

from .ct_text import TextTowerExclusions
from .ct_w4a8_schema import channel_int4_group as _channel_int4
from .ct_w4a8_schema import has_channel_w4a8_group, schema_matches
from .ct_w4a8_weights import RawCTParameters
from .dsv41_channel_fp8 import _is_hcu, _is_v41
from .hy4_ct_policy import is_hy4

# None is an explicit unquantized projection, not a missing CT rule.
_MISSING = object()


def expand_codes(packed):
    """Use the CT reference unpacker on bounded batches of expert rows."""
    if packed.dtype != torch.int32 or packed.ndim != 3 or not packed.is_contiguous():
        raise ValueError("Expected contiguous INT32 expert codes [experts, rows, K/8]")
    size = packed.shape[-1] * 8
    codes = torch.empty((*packed.shape[:2], size), dtype=torch.int8, device=packed.device)
    rows = max(1, (4 * 1024 * 1024) // size)
    src, dst = packed.flatten(0, 1), codes.flatten(0, 1)
    for start in range(0, src.shape[0], rows):
        out = dst[start:start + rows]
        out.copy_(unpack_from_int32(src[start:start + rows], 4, out.shape))
    return codes


class ChannelW4A8Method(CompressedTensorsW8A8Int8MoEMethod):
    def create_weights(self, layer, num_experts, hidden_size,
                       intermediate_size_per_partition, params_dtype, **attrs):
        if self.moe.has_bias or not self.moe.is_act_and_mul:
            raise ValueError("Channel W4A8 requires bias-free gated experts")
        self.packed = RawCTParameters(
            layer, num_experts, hidden_size, intermediate_size_per_partition,
            attrs["weight_loader"],
        )
        layer.w13_input_scale = layer.w2_input_scale = None

    def process_weights_after_loading(self, layer):
        if self.packed.state != "loaded":
            raise RuntimeError("Channel W4A8 experts already converted")
        self.packed.state = "converting"
        for name in ("w13_weight", "w2_weight"):
            codes = expand_codes(getattr(layer, name + "_packed"))
            layer.register_parameter(name, torch.nn.Parameter(codes, requires_grad=False))
            delattr(layer, name + "_packed")
        super().process_weights_after_loading(layer)
        self.packed.state = "ready"


def _token_quantized_ht(kernel):
    # Core 0.36's HT receiver requests per-tensor quantization after BF16
    # dispatch. That produces a BF16 scalar where the INT8 op requires FP32.
    # Reuse the CT token-wise receiver, keeping Core's buffer and experts.
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel

    from ..moe.ct_w4a8_prepare import DeepEPHTPrepareAndFinalize, HcuCTHTPrepareAndFinalize

    native = kernel.prepare_finalize
    if type(native) is not DeepEPHTPrepareAndFinalize:
        return kernel
    prepare = HcuCTHTPrepareAndFinalize(
        native.buffer, native.num_dispatchers(), native.dp_size, native.rank_expert_offset,
    )
    return FusedMoEKernel(prepare, kernel.fused_experts)


class DeepEPChannelInt8Method(CompressedTensorsW8A8Int8MoEMethod):
    """Keep Core's INT8 weights and kernel selection in a mixed CT checkpoint."""

    def __init__(self, weight, activation, moe, prefix):
        from vllm.config import get_current_vllm_config

        super().__init__(weight, activation, moe, prefix)
        self._config = get_current_vllm_config()

    def process_weights_after_loading(self, layer):
        from vllm.model_executor.layers.fused_moe.oracle.int8 import Int8MoeBackend

        from .ct_w4a8 import use_pcp_ht_break
        from .ct_w4a8_method import _resolve_deferred_reduction

        super().process_weights_after_loading(layer)
        backend = self.moe.moe_parallel_config.all2all_backend
        self._pcp_ht_break = False
        if self.int8_backend == Int8MoeBackend.TRITON and backend == "deepep_high_throughput":
            native = self.moe_kernel
            self.moe_kernel = _token_quantized_ht(native)
            self._pcp_ht_break = self.moe_kernel is not native and use_pcp_ht_break(
                self._config, backend)
        _resolve_deferred_reduction(self._config, self.moe, self.moe_kernel)

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        # The draft has a separate capture from the packed target. A dynamic
        # HT dispatch waits on the host for counts from the submitted kernels.
        if self._pcp_ht_break:
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

            if BreakableCUDAGraphCapture.is_active():
                from ..dsv4_breakable import apply_ht_capture

                return apply_ht_capture(
                    self.moe_kernel, x, layer.w13_weight, layer.w2_weight,
                    topk_weights=topk_weights, topk_ids=topk_ids, activation=layer.activation,
                    global_num_experts=layer.global_num_experts, expert_map=layer.expert_map,
                    apply_router_weight_on_input=layer.apply_router_weight_on_input,
                    shared_experts=shared_experts, shared_experts_input=shared_experts_input,
                )
        return super().apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)


def _channel_int8(scheme):
    from ..environment import optional_custom_ops_allowed

    return (isinstance(scheme, dict) and scheme.get("format") == "int-quantized"
            and not scheme.get("output_activations")
            and schema_matches(scheme.get("weights"), scheme.get("input_activations"),
                               weight_bits=8)
            and _is_hcu() and optional_custom_ops_allowed())


def _deep_ep_int8(scheme, moe):
    return (_channel_int8(scheme) and moe.moe_parallel_config.use_ep
            and moe.moe_parallel_config.all2all_backend in (
                "deepep_high_throughput", "deepep_low_latency"))


def _int8_method(scheme, moe, prefix):
    weight, activation = scheme["weights"], scheme["input_activations"]
    try:
        return DeepEPChannelInt8Method(weight, activation, moe, prefix)
    except NotImplementedError as exc:
        # Core 0.36 TritonExperts only accepts Standard activations. Never
        # override an explicit backend or retry a failure during execution.
        if (moe.moe_backend != "auto"
                or moe.moe_parallel_config.all2all_backend != "deepep_low_latency"
                or not str(exc).startswith("No Int8 MoE backend supports the deployment configuration")):
            raise
        from .ct_int8_ll import MaskedChannelInt8Method

        return MaskedChannelInt8Method(weight, activation, moe)


class ChannelW4A8Config(TextTowerExclusions, CompressedTensorsConfig):
    @classmethod
    def _quantization_scheme_map_from_config(cls, config):
        schemes = super()._quantization_scheme_map_from_config(config)
        # Core represents an inherited group format as None in this map.
        # Resolve only channel INT4. Preserve explicit mixed-precision groups.
        for scheme in schemes.values():
            if scheme.get("format") is None and _channel_int4(scheme, config.get("format")):
                scheme["format"] = config["format"]
        return schemes

    @classmethod
    def get_name(cls):
        return "hcu_channel_w4a8"

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if (user_quant not in (None, "compressed-tensors", cls.get_name())
                or not isinstance(hf_quant_cfg, dict)
                or hf_quant_cfg.get("quant_method") != "compressed-tensors"
                or not _is_hcu() or _is_v41(hf_config) or is_hy4(hf_config)):
            return None
        if has_channel_w4a8_group(hf_quant_cfg):
            from ..ct_w4a8_activation import check_health
            check_health()
            return cls.get_name()
        return None

    def apply_vllm_mapper(self, hf_to_vllm_mapper):
        super().apply_vllm_mapper(hf_to_vllm_mapper)
        # Core preserves unqualified CT targets as class names. lm_head is
        # a checkpoint path when a multimodal wrapper prefixes the text tower.
        name = "lm_head"
        if name in self.target_scheme_map or name in self.ignore:
            mapped = hf_to_vllm_mapper.apply_list([name])
            if mapped and mapped[0] != name and mapped[0].endswith(".lm_head"):
                if name in self.target_scheme_map:
                    self.target_scheme_map.setdefault(mapped[0], self.target_scheme_map[name])
                if name in self.ignore and mapped[0] not in self.ignore:
                    self.ignore.append(mapped[0])

    def _add_fused_moe_to_target_scheme_map(self):
        # Core adds a class fallback for Linear. An explicit RoutedExperts
        # target can share the very same scheme, including after deepcopy.
        missing = "RoutedExperts" not in self.target_scheme_map
        super()._add_fused_moe_to_target_scheme_map()
        if missing:
            self._experts_from_linear = "RoutedExperts" in self.target_scheme_map

    def _has_expert_rule(self, layer, name, *, direct=False):
        mapping = {} if direct else self.packed_modules_mapping
        if should_ignore_layer(name, self.ignore, mapping):
            return True
        target = find_matched_target(name, layer, self.target_scheme_map.keys(), mapping)
        return target is not None and not (
            target == "RoutedExperts" and getattr(self, "_experts_from_linear", False))

    def _stacked_expert_rules(self, layer, prefix, projections):
        # Use Core's stacked names and direct-name precedence. Inspect each
        # component when a fused match would otherwise report just shard zero.
        gate_up = {("gate_proj", "up_proj"): "gate_up_proj", ("w1", "w3"): "w13"}.get(
            projections[:2])
        for proj in projections:
            if proj is None:
                continue
            if gate_up and proj in projections[:2]:
                fused = f"{prefix}.{gate_up}"
                if self._has_expert_rule(layer, fused, direct=True):
                    yield proj, fused
                    continue
            name = f"{prefix}.{proj}"
            if self._has_expert_rule(layer, name):
                yield proj, name

    def _draft_expert_scheme(self, layer, prefix):
        """Resolve a single decoder group without overriding native layer rules."""
        index = getattr(self, "_draft_index", None)
        if index is None or not ("." + prefix).endswith(f".model.layers.{index}.mlp.experts"):
            return None
        projections = (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name,
                       layer.ckpt_down_proj_name)

        first = None
        for expert in range(layer.moe_config.num_logical_experts):
            for proj in projections:
                suffix = f"{expert}.{proj}"
                if self._has_expert_rule(layer, f"{prefix}.{suffix}"):
                    return None
                alias = self.get_scheme_dict(layer, f"model.decoder.mlp.experts.{suffix}")
                if not _channel_int4(alias) or (first is not None and alias != first):
                    return None
                first = alias

        if any(self._stacked_expert_rules(layer, prefix, projections)):
            return None
        return first

    def _stacked_scheme(self, layer, prefix, projections):
        # Numbered names, explicit class targets and ignore win per projection.
        # A class inferred from Linear must not hide a stacked checkpoint.
        if "RoutedExperts" in self.target_scheme_map and not getattr(self, "_experts_from_linear", False):
            return _MISSING
        stacked = dict(self._stacked_expert_rules(layer, prefix, projections))
        if not stacked:
            return _MISSING
        # Do not evaluate lower-priority fused rules that no expert needs.
        cache = {}
        resolved = _MISSING
        for expert in range(layer.moe_config.num_logical_experts):
            for proj in projections:
                if proj is None:
                    continue
                name = f"{prefix}.{expert}.{proj}"
                if self._has_expert_rule(layer, name):
                    scheme = self.get_scheme_dict(layer, name)
                elif proj in stacked:
                    key = stacked[proj]
                    if key not in cache:
                        cache[key] = self.get_scheme_dict(layer, key)
                    scheme = cache[key]
                else:
                    scheme = _MISSING
                if scheme is _MISSING or (resolved is not _MISSING and scheme != resolved):
                    raise ValueError(f"Fused MoE requires uniform stacked projections in {prefix}: "
                                     f"expert {expert} {proj} differs, is missing or ignored")
                resolved = scheme
        return resolved

    def _require_uniform_experts(self, layer, prefix, projections, scheme, kind):
        # Core 0.36 also samples only expert zero. Falling back on a
        # conflict would still give the entire fused layer that scheme.
        for expert in range(1, layer.moe_config.num_logical_experts):
            for proj in projections:
                if proj is not None and self.get_scheme_dict(layer, f"{prefix}.{expert}.{proj}") != scheme:
                    raise ValueError(
                        f"{kind} requires uniform projections in {prefix}: "
                        f"expert {expert} {proj} differs or is ignored")

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            self._add_fused_moe_to_target_scheme_map()
            projections = (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name,
                           layer.ckpt_down_proj_name)
            schemes = [self.get_scheme_dict(layer, f"{prefix}.0.{proj}") for proj in projections
                       if proj is not None]
            numbered = schemes[0]
            uniform = all(item == numbered for item in schemes)
            packed = uniform and _channel_int4(numbered)
            if not packed:
                draft = self._draft_expert_scheme(layer, prefix)
                if draft is not None:
                    return channel_moe_method(draft, layer.moe_config, prefix)
            if all(item is None or _channel_int4(item) or _channel_int8(item) for item in schemes):
                scheme = self._stacked_scheme(layer, prefix, projections)
                stacked = scheme is not _MISSING
                if not stacked:
                    if not uniform:
                        return super().get_quant_method(layer, prefix)
                    scheme = numbered
                if _channel_int4(scheme):
                    if not stacked:
                        kind = "MTP W4A8" if hasattr(self, "_draft_index") else "W4A8"
                        self._require_uniform_experts(layer, prefix, projections, scheme, kind)
                    return channel_moe_method(scheme, layer.moe_config, prefix)
                if _deep_ep_int8(scheme, layer.moe_config):
                    if not stacked:
                        self._require_uniform_experts(layer, prefix, projections, numbered, "DeepEP INT8")
                    return _int8_method(scheme, layer.moe_config, prefix)
                if stacked and (not uniform or scheme != numbered):
                    # Core samples expert zero. Supply the verified class only
                    # for this lookup, without changing another layer's rules.
                    from copy import copy

                    native = copy(self)
                    native.target_scheme_map = {} if scheme is None else {"RoutedExperts": scheme}
                    return super(ChannelW4A8Config, native).get_quant_method(layer, prefix)
        return super().get_quant_method(layer, prefix)


def single_decoder_config(config):
    """Keep CT alias resolution local to the draft. No changes to the target."""
    from copy import copy, deepcopy

    from ..environment import optional_custom_ops_allowed

    quant = getattr(config, "quant_config", None)
    if not isinstance(quant, ChannelW4A8Config) or not optional_custom_ops_allowed():
        return config
    hf = config.model_config.hf_config
    index = getattr(hf, "num_hidden_layers", None)
    if (getattr(hf, "num_nextn_predict_layers", None) != 1
            or type(index) is not int or index < 1):
        return config
    draft = copy(config)
    draft.quant_config = copy(quant)
    draft.quant_config.target_scheme_map = deepcopy(quant.target_scheme_map)
    draft.quant_config._draft_index = index
    return draft


def channel_moe_method(scheme, moe, prefix):
    """Honor an explicit packed backend without silently widening INT4."""
    if moe.moe_backend == "deep_gemm_mega_moe" and _channel_int4(scheme):
        from ..moe.deepgemm_megamoe import (
            HcuDeepGemmMegaMoEMethod,
            supports_deepgemm_megamoe,
        )

        if supports_deepgemm_megamoe(moe, quant_mode="w4a8"):
            return HcuDeepGemmMegaMoEMethod(
                scheme["weights"],
                scheme["input_activations"],
                moe,
                prefix,
                quant_mode="w4a8",
            )
        raise ValueError(
            "Channel W4A8 --moe-backend deep_gemm_mega_moe requires an eligible "
            "HCU EP topology (H%256==0, IH%256==0 for gfx938 W4A8 MLS or eager "
            "H%512==0/IH%256==0 for legacy/HangFix)"
        )
    if moe.moe_backend == "deep_gemm":
        from .ct_w4a8 import make_packed_method

        return make_packed_method(scheme, moe)
    if moe.moe_backend == "aiter" and _channel_int4(scheme):
        from .ct_aiter_tp import CTTPAiterW4A8Method, supports_packed_tp

        if supports_packed_tp(scheme, moe):
            return CTTPAiterW4A8Method(moe)
    return ChannelW4A8Method(scheme["weights"], scheme["input_activations"], moe, prefix)
