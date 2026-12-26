# SPDX-License-Identifier: Apache-2.0
"""V4 Flash PCP8. Keep native model, hash router, weight loop and MRV2 sampling."""
from copy import copy
from types import MethodType

import torch
from hcu_adapter.bridges.vllm_dsv41.constructors import bind_constructor
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.utils import should_ignore_layer
from vllm.model_executor.layers.quantization.utils.config_utils import is_equal_or_regex_match
from vllm.models.deepseek_v4.amd import model as core
from vllm.models.deepseek_v41.amd.model import DeepseekV4MixtureOfExperts

from .. import dsv4_prefill as scope
from .. import static_eplb_runtime as placement
from ..moe.dsv41_deepgemm import HcuDSV41DeepGemmMethod
from ..moe.dsv41_megamoe import HcuDSV41MegaMoEMethod
from .dsv4_attention import V4Attention, V4State


class _FlashShape:
    v4_flash = True
    supports_swa_bounded_replay = False
    supports_dspark = False


class V4MegaMoE(_FlashShape, HcuDSV41MegaMoEMethod):
    pass


class V4DeepGemm(_FlashShape, HcuDSV41DeepGemmMethod):
    is_scale_swizzled = False

    # With static placement and out-of-place HT, let Core's SharedExperts
    # launch on its aux stream before routing instead of during combine.
    # Core still owns the threshold, stream guards and synchronization.
    @property
    def mk_can_overlap_shared_experts(self) -> bool:
        return False


def _quant_prefixes(prefix, checkpoint):
    # Core can rename DSpark mtp.* rules to model.mtp.* before construction.
    if checkpoint is None:
        return (prefix,)
    return prefix, checkpoint, f"model.{checkpoint}"


def _projection_scheme(config, layer, names):
    """Resolve all names of one logical projection before Core picks a method."""
    for name in names:
        if should_ignore_layer(name, config.ignore):
            return name, None

    # CT prioritizes exact names over regexes, then falls back to the module
    # class. Conflicting schemes at the same priority must not
    # make the result depend on alias order or config group order.
    targets = config.target_scheme_map
    matches = [(name, name) for name in names if name in targets]
    if not matches:
        matches = [(name, rule) for rule in targets if rule.startswith("re:")
                   for name in names if is_equal_or_regex_match(name, rule)]
    if not matches:
        return names[-1], config.get_scheme_dict(layer, names[-1])

    def scheme(rule):
        value = targets[rule]
        if value.get("format") is None:
            return dict(value, format=config.quant_format)
        return value

    name, rule = matches[0]
    selected = scheme(rule)
    for _, other in matches[1:]:
        if scheme(other) != selected:
            raise ValueError(f"Conflicting quantization rules for {name}: {rule} and {other}")
    return name, selected


def _expert_quant_args(config, layer, prefix, *, checkpoint=None):
    # Follow Core's CompressedTensorsMoEMethod projection matching. Both
    # target expansion and format resolution mutate the scheme map.
    local = copy(config)
    local.target_scheme_map = {k: v.copy() for k, v in config.target_scheme_map.items()}
    local._add_fused_moe_to_target_scheme_map()
    # Group the loader's and the checkpoint's names by logical projection.
    # Physical EPLB slots do not introduce additional checkpoint weights.
    projections = (
        dict.fromkeys((layer.ckpt_gate_proj_name, "w1")),
        dict.fromkeys((layer.ckpt_up_proj_name, "w3")),
        dict.fromkeys((layer.ckpt_down_proj_name, "w2")),
    )
    scheme = None
    prefixes = _quant_prefixes(prefix, checkpoint)
    for expert in range(layer.moe_config.num_logical_experts):
        for aliases in projections:
            names = tuple(f"{base}.{expert}.{part}" for base in prefixes
                          for part in aliases)
            name, current = _projection_scheme(local, layer, names)
            if current is None or (scheme is not None and current != scheme):
                raise ValueError(f"{name} does not share the fused Channel-FP8 scheme")
            scheme = current
    if scheme is None:
        raise ValueError(f"{prefix} requires at least one logical Channel-FP8 expert")
    w, a = scheme.get("weights"), scheme.get("input_activations")
    if (not local._is_fp8_w8a8(w, a) or scheme.get("format") != "float-quantized"
            or w.num_bits != 8 or w.strategy != "channel" or w.block_structure or w.actorder
            or a.num_bits != 8 or a.strategy != "token" or not a.dynamic or not a.symmetric
            or scheme.get("output_activations")):
        raise ValueError(f"{prefix} requires Channel-FP8 weights and dynamic token FP8 inputs")
    return w, a


def _method(self, layer, prefix):
    if not isinstance(layer, RoutedExperts):
        return CompressedTensorsConfig.get_quant_method(self, layer, prefix)
    w, a = _expert_quant_args(self, layer, prefix)
    backend = get_current_vllm_config().kernel_config.moe_backend
    provider = V4MegaMoE if backend == "deep_gemm_mega_moe" else V4DeepGemm
    return provider(w, a, layer.moe_config, prefix)


def _factory(*args, **kwargs):
    cfg = get_current_vllm_config()
    extra = placement.moe_eplb_kwargs(cfg, kwargs["prefix"])
    return core.FusedMoEFactory(*args, **{**kwargs, **extra})


class V4Gate(core.GateLinear):
    def forward(self, x):
        # Preserve v0.28 BF16 rounding before FP32 expert scoring.
        if self.allow_cublas_router_gemm and x.dtype == self.weight.dtype == torch.bfloat16:
            return self._return(torch.mm(x, self.weight.T).float())
        return super().forward(x)


_init_moe = bind_constructor(
    core.DeepseekV4MoE.__init__,
    "f27497dc4d7c8e4fcb248ff9143424de6a7f0aadd3b8693c2fcab28f60aa605a",
    {"FusedMoEFactory": _factory, "GateLinear": V4Gate},
)


class V4MoE(core.DeepseekV4MoE):
    experts_intermediate_pad = 0

    def __init__(self, vllm_config, prefix="", **kwargs):
        _init_moe(self, vllm_config, prefix=prefix, **kwargs)
        self.n_logical_experts = self.n_routed_experts
        placement.publish_physical_metadata(self, vllm_config, prefix)


class _SplitProjection(torch.nn.Module):
    """Select the Adapter's staged mHC pre projection for V4 Flash."""

    def __init__(self, op, splits, *, mega_moe=False):
        super().__init__()
        self.op = op
        self.splits = splits
        self.mega_moe = mega_moe

    def forward(self, *args, **kwargs):
        splits = self.splits
        if splits == "auto":
            # Core passes residual by name for pre and as arg 1 for post+pre.
            residual = kwargs["residual"] if "residual" in kwargs else args[1]
            rows = residual.shape[0]
            # Short MegaMoE prompts are sensitive to the reduction order.
            # Use the intermediate split at the first full PCP8 tile.
            if self.mega_moe and rows <= 512:
                splits = 1 if rows < 512 else 16
            else:
                splits = 32 if rows <= 512 else 16 if rows <= 1024 else 8
        return self.op(*args, n_splits=splits, **kwargs)


def _projection(op):
    from hcu_adapter.bridges import vllm_mhc

    mode = vllm_mhc.selected_mode()
    if mode != "aiter":
        return op
    value = vllm_mhc.selected_split_k(mode)
    backend = get_current_vllm_config().kernel_config.moe_backend
    return _SplitProjection(op, "auto" if value == "auto" else int(value),
                            mega_moe=backend == "deep_gemm_mega_moe")


class V4Decoder(core.DeepseekV4DecoderLayer):
    __init__ = bind_constructor(
        core.DeepseekV4DecoderLayer.__init__,
        "d77cd61c88c16f7464cee344863802516aef15e89130dc6fa1741e55e183d8cb",
        {"DeepseekV4ROCMAiterMLAAttention": V4Attention, "DeepseekV4MoE": V4MoE,
         "MHCPreOp": lambda: _projection(core.MHCPreOp()),
         "MHCFusedPostPreOp": lambda: _projection(core.MHCFusedPostPreOp())},
    )


class V4Backbone(core.DeepseekV4Model):
    __init__ = bind_constructor(
        core.DeepseekV4Model.__init__,
        "2efa8b4f5625bd576df0d7c84ed31ec05efbd6b973638a3f6734497b4e42520e",
        {"DeepseekV4DecoderLayer": V4Decoder},
    )


class HcuV4PrefillForCausalLM(core.DeepseekV4ForCausalLM, DeepseekV4MixtureOfExperts):
    model_cls = V4Backbone

    def get_model_state_cls(self):
        return V4State

    def __init__(self, *, vllm_config, prefix=""):
        scope.check_health()
        scope.validate(vllm_config)
        if not placement.validate_config(vllm_config):
            raise ValueError("V4 prefill requires hcu_static_eplb")
        if not isinstance(vllm_config.quant_config, CompressedTensorsConfig):
            raise ValueError("V4 prefill requires the Core compressed-tensors loader")
        # Private configuration only. Preserve CT linear selection and exclusions.
        cfg = copy(vllm_config)
        cfg.quant_config = copy(cfg.quant_config)
        cfg.quant_config.get_quant_method = MethodType(_method, cfg.quant_config)
        super().__init__(vllm_config=cfg, prefix=prefix)
        self._placement_config = cfg
        self.moe_mlp_layers = [layer.ffn for layer in self.model.layers]
        self.moe_layers = [layer.experts for layer in self.moe_mlp_layers]
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.expert_weights = []
        self.extract_moe_parameters(self.moe_mlp_layers[0])

    def load_weights(self, weights):
        placement.bind_placement(self, self._placement_config)
        # CT registers channel scales without the native block-FP8 _inv suffix.
        weights = ((name.removesuffix(".scale") + ".weight_scale"
                    if name.endswith(".scale") else name, tensor) for name, tensor in weights)
        return super().load_weights(weights)

    def process_weights_after_loading(self):
        super().process_weights_after_loading()
        cfg = self._placement_config
        placement.bind_placement(self, cfg, bind_weight_loaders=False)
        placement.install_routing(self, cfg)
        core.logger.info("DeepSeek V4 static routing ready: layers=%d physical=%d local=%d",
                         self.num_moe_layers, self.num_physical_experts,
                         self.num_local_physical_experts)
