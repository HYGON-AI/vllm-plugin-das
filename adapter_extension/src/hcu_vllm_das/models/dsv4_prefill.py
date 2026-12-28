# SPDX-License-Identifier: Apache-2.0
"""V4 Flash PCP8. Keep native model, hash router, weight loop and MRV2 sampling."""
from copy import copy
from functools import partial
from types import MethodType

import torch
from hcu_adapter.bridges.vllm_dsv41.constructors import bind_constructor
from vllm.config import get_current_vllm_config
from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonFP8ScaledMMLinearKernel
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    scaled_mm_kernel,
    triton_scaled_mm,
)
from vllm.model_executor.layers.quantization.compressed_tensors.utils import should_ignore_layer
from vllm.model_executor.layers.quantization.utils.config_utils import is_equal_or_regex_match
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8DynamicTokenSym
from vllm.models.deepseek_v4.amd import model as core
from vllm.models.deepseek_v41.amd.model import DeepseekV4MixtureOfExperts

from .. import dsv4_prefill as scope
from .. import static_eplb_runtime as placement
from ..environment import _flag, optional_custom_ops_allowed
from ..hy4_constructor import bind_constructor as bind_launch
from ..moe.dsv41_deepgemm import HcuDSV41DeepGemmMethod
from ..moe.dsv41_megamoe import HcuDSV41MegaMoEMethod
from .dsv4_attention import V4Attention, V4State


class _FlashShape:
    v4_flash = True
    supports_swa_bounded_replay = False
    supports_dspark = False


class V4MegaMoE(_FlashShape, HcuDSV41MegaMoEMethod):
    supports_dspark = True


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
    "3396ecd9e48af5d6c094d392ffb62ad4271ec94cea4c42e6a037c5f398d26610",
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


class _PrefillLaunch:
    def __getitem__(self, grid):
        return partial(scaled_mm_kernel[grid], num_warps=4, num_stages=1)


_prefill_mm = bind_launch(triton_scaled_mm, {"scaled_mm_kernel": _PrefillLaunch()})
_PROJECTIONS = frozenset({(1536, 4096), (32768, 1024), (4096, 8192),
                          (8192, 1024), (4096, 4096), (4096, 2048)})


def _unsupported_fp8(exc):
    message = str(exc).lower()
    return (isinstance(exc, NotImplementedError)
            or "hipblas_status_not_supported" in message
            or ("_scaled_mm" in message and any(
                reason in message for reason in ("not supported", "not implemented",
                                                 "only supported")))
            or "float8_e4m3fn is only supported" in message)


_FP8_UNAVAILABLE = object()


def _native_fp8(a, b, sa, sb):
    try:
        return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
    except torch.OutOfMemoryError:
        raise
    except (NotImplementedError, RuntimeError) as exc:
        if not _unsupported_fp8(exc):
            raise
        core.logger.warning_once("V4 Flash FP8 channelwise GEMM unavailable: %s", exc)
        # A missing algorithm (including HIPBLAS_STATUS_NOT_SUPPORTED) only
        # rules out this GEMM. Disable all sizes only on a platform mismatch.
        message = str(exc).lower()
        if ("_scaled_mm is only supported on cuda devices" in message
                or "float8_e4m3fn is only supported for rocm" in message):
            return _FP8_UNAVAILABLE
        return None


def _probe_stream_fp8(device):
    """Return unsupported (M, N, K) probes, or None for an unavailable backend."""
    misses = set()
    for n, k in sorted(_PROJECTIONS):
        a = torch.zeros((2048, k), device=device, dtype=torch.float8_e4m3fn)
        b = torch.zeros((n, k), device=device, dtype=a.dtype)
        sa = torch.ones((2048, 1), device=device, dtype=torch.float32)
        sb = torch.ones((1, n), device=device, dtype=torch.float32)
        result = _native_fp8(a, b.T, sa, sb)
        if result is _FP8_UNAVAILABLE:
            return None
        if result is None:
            misses.add((2048, n, k))
    return frozenset(misses)


class _PrefillFP8(TritonFP8ScaledMMLinearKernel):
    """Dispatch aligned gfx938 row/column scaled GEMMs on the caller stream."""

    use_lt = False
    stream_fp8 = False
    _unsupported_shapes = frozenset()

    def apply_scaled_mm(self, *, A, B, out_dtype, As, Bs, bias, output_shape):
        m, k = A.shape
        n = B.shape[1]
        # Full 4K PCP8 requests contribute 512 rows each. Keep the original
        # small-batch backend on a miss, even if the large-batch LT path works.
        small = m in (512, 1024, 1536)
        if ((small or (2048 <= m <= 6400 and m % 128 == 0))
                and (n, k) in _PROJECTIONS
                and A.dtype == B.dtype == torch.float8_e4m3fn
                and out_dtype == torch.bfloat16 and bias is None):
            # ROCm torch._scaled_mm consumes A scales [M,1] and weight
            # scales [1,N]. Its output belongs to the calling stream, so
            # both attention and shared experts can avoid a second buffer.
            if (self.stream_fp8 and (m, n, k) not in self._unsupported_shapes
                    and A.is_contiguous() and B.t().is_contiguous()
                    and As.dtype == Bs.dtype == torch.float32
                    and As.numel() == m and Bs.numel() == n
                    and not torch.cuda.is_current_stream_capturing()):
                result = _native_fp8(A, B, As.reshape(m, 1).contiguous(),
                                     Bs.reshape(1, n).contiguous())
                if result is _FP8_UNAVAILABLE:
                    self.stream_fp8 = False
                elif result is None:
                    # Copy on write: startup probes are shared, runtime misses are local.
                    self._unsupported_shapes |= {(m, n, k)}
                else:
                    return result.view(*output_shape)
            if small:
                return super().apply_scaled_mm(A=A, B=B, As=As, Bs=Bs, out_dtype=out_dtype,
                                               bias=bias, output_shape=output_shape)
            # Keep shared experts on their own stream to overlap with routed
            # experts. The adapter's LightOp handle belongs to the default
            # stream. Fence both directions for the attention projections.
            if ((n, k) not in {(4096, 4096), (4096, 2048)}
                    and self.use_lt and not torch.cuda.is_current_stream_capturing()):
                caller = torch.cuda.current_stream(A.device)
                owner = torch.cuda.default_stream(A.device)
                # Allocate the result on the consuming stream. The vendor's
                # 256 MiB temporaries must be reusable on the owner stream
                # immediately, even when the CPU queues many layers ahead.
                out = A.new_empty(output_shape, dtype=out_dtype)
                owner.wait_stream(caller)
                with torch.cuda.stream(owner):
                    out.copy_(super().apply_scaled_mm(
                        A=A, B=B, As=As, Bs=Bs, out_dtype=out_dtype,
                        bias=bias, output_shape=output_shape))
                caller.wait_stream(owner)
                return out
            return _prefill_mm(A, B, As.contiguous(), Bs.contiguous(), out_dtype).view(*output_shape)
        return super().apply_scaled_mm(A=A, B=B, As=As, Bs=Bs, out_dtype=out_dtype,
                                       bias=bias, output_shape=output_shape)


def _tune_prefill(model):
    if not torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.startswith("gfx938"):
        return
    from vllm.model_executor.kernels.linear.scaled_mm import triton as backend
    route = getattr(backend, "_hcu_lightop_scaled_mm", None)
    use_lt = bool(route) and backend.triton_scaled_mm is route[0]
    misses = None
    if (use_lt and _flag("HCU_DSV4_PCP_STREAM_FP8", default=True)
            and callable(getattr(torch, "_scaled_mm", None))):
        misses = _probe_stream_fp8(torch.cuda.current_device())
    stream_fp8 = misses is not None
    count = 0
    for layer in model.modules():
        scheme = getattr(layer, "scheme", None)
        kernel = getattr(scheme, "fp8_linear", None)
        if (type(kernel) is TritonFP8ScaledMMLinearKernel
                and kernel.config.activation_quant_key == kFp8DynamicTokenSym):
            scheme.fp8_linear = _PrefillFP8(kernel.config, kernel.layer_param_names)
            scheme.fp8_linear.use_lt = use_lt
            scheme.fp8_linear.stream_fp8 = stream_fp8
            if misses:
                scheme.fp8_linear._unsupported_shapes = misses
            count += 1
    core.logger.info_once("V4 Flash gfx938 prefill FP8: %d projections, LT=%s, caller stream=%s",
                          count, use_lt, stream_fp8)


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
        "23e7e3f85c4088d9cb7f24355b15714ddc3a0fe5978b88e18728e333cb19ade8",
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
        if optional_custom_ops_allowed() and _flag("HCU_DSV4_PCP_LARGE_FP8", default=True):
            _tune_prefill(self.model)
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
