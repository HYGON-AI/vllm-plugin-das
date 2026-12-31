# SPDX-License-Identifier: Apache-2.0
"""Use the upstream Hy4 DFly draft for HCU compressed-tensors checkpoints."""

from contextvars import ContextVar
from copy import copy
from functools import wraps

from hcu_adapter.infra import hcu_env, post_import

from .quantization.ct_w4a8_schema import schema_matches
from .quantization.hy4_ct_policy import NAME

_backend = ContextVar("hy4_hcu_draft_backend", default=None)


def _flash_platform(target):
    arch = hcu_env.arch_name()
    if arch == "gfx938":
        return True
    if arch != "gfx936":
        return False
    # A CT provider can also describe FP8. Check the same serialized config
    # as Core, including the INT8 draft group in mixed INT4 checkpoints.
    config = getattr(getattr(target, "model_arch_config", None), "quantization_config", None)
    if not isinstance(config, dict) or config.get("quant_method") != "compressed-tensors":
        return False
    groups = config.get("config_groups")
    if not isinstance(groups, dict):
        return False
    bits = set()
    for group in groups.values():
        if not isinstance(group, dict):
            return False
        w, a = group.get("weights"), group.get("input_activations")
        if not isinstance(w, dict) or not isinstance(a, dict):
            return False
        width = w.get("num_bits")
        if width not in (4, 8) or not schema_matches(w, a, weight_bits=width):
            return False
        bits.add(width)
    return bits == ({4, 8} if target.quantization == "hcu_channel_w4a8" else {8})


def _flash_ct(spec):
    """Use the correction mode from Core's derived Flash draft."""
    target = getattr(spec, "target_model_config", None)
    text = getattr(target, "hf_text_config", None)
    draft = getattr(getattr(spec, "draft_model_config", None), "hf_config", None)
    fusion = getattr(draft, "mtp_fusion", None)
    logit = getattr(draft, "enable_logit_correction", False)
    correction = fusion == "fuse012" and logit is True
    if fusion == "slot0":
        # Core 0.36 predates the logit and fuse012 flags. Its defaults
        # must not reinterpret a newer checkpoint as a hidden-only draft.
        source = getattr(target, "hf_config", text)
        default = "fuse012" if getattr(source, "dfly_use_mtp_fuse012", False) else "slot0"
        correction = (
            logit is False
            and getattr(draft, "enable_hidden_correction", False) is True
            and getattr(source, "dfly_enable_logit_correction", False) is False
            and getattr(source, "dfly_mtp_fusion", default) == fusion
        )
    return (
        getattr(text, "model_type", None) == "hy_v4_flash"
        and target.quantization in ("hcu_channel_w4a8", "compressed-tensors")
        and getattr(draft, "model_type", None) == "hy_v4_dfly"
        and correction
        and hcu_env.vllm_custom_ops_allowed()
        and _flash_platform(target)
    )


def _adapt(upstream, cls, spec):
    target, draft = spec.target_model_config, spec.draft_model_config
    standard = cls.target_model_type == "hy_v4" and target.quantization == NAME
    flash = (cls.target_model_type == "hy_v4_flash"
             and target.quantization == "hcu_channel_w4a8" and _flash_ct(spec))
    if not (flash or (standard and hcu_env.arch_name() == "gfx938")):
        return upstream(cls, spec)
    # Expose the serialized CT format to Core's checkpoint validator without
    # changing the selected runtime method or the shared target ModelConfig.
    # Core 0.36 derives a dense draft without the legacy target marker.
    # Its freshly parsed checkpoint therefore uses the generic CT provider.
    if draft.quantization not in (NAME, "hcu_channel_w4a8", "compressed-tensors"):
        raise ValueError("Hy4 DFly must use the target CT checkpoint")
    shadow = copy(spec)
    shadow.target_model_config = copy(target)
    shadow.draft_model_config = copy(draft)
    shadow.target_model_config.quantization = "compressed-tensors"
    shadow.draft_model_config.quantization = "compressed-tensors"
    if spec.quantization == target.quantization:
        shadow.quantization = "compressed-tensors"
    upstream(cls, shadow)
    draft.model_weights = shadow.draft_model_config.model_weights


def _bind_config(module):
    cls = module.HYV4DFlySpeculatorConfig
    upstream = cls.adapt_draft_model_config.__func__
    if getattr(upstream, "_hcu_hy4_ct", False):
        return

    @wraps(upstream)
    def adapt(cls, spec):
        return _adapt(upstream, cls, spec)

    verify = cls.verify_platform.__func__

    @wraps(verify)
    def verify_platform(cls, spec):
        if cls.target_model_type == "hy_v4_flash" and _flash_ct(spec):
            from hcu_adapter.kernels.vllm_sparse_flashmla_dtk import HcuSparseFlashMLABackend

            if HcuSparseFlashMLABackend.supports_sink():
                return
        if (cls.target_model_type == "hy_v4"
                and spec.target_model_config.quantization == NAME
                and hcu_env.arch_name() == "gfx938"):
            # The draft below resolves the same sink-enabled HCU sparse MLA
            # provider as its target. Other platforms keep Core's own guard.
            return
        return verify(cls, spec)

    cls.verify_platform = classmethod(verify_platform)
    adapt._hcu_hy4_ct = True
    cls.adapt_draft_model_config = classmethod(adapt)


def _bind_draft(module):
    cls = module.HYV4DFlyQuantizationConfig
    upstream = cls.get_scheme_dict
    if getattr(upstream, "_hcu_hy4_ct", False):
        return

    @wraps(upstream)
    def get_scheme(self, layer, layer_name=None):
        if (
            getattr(self, "_hcu_int8", False)
            and layer_name
            and layer_name.startswith(self.model_prefix)
        ):
            key = layer_name.removeprefix(self.model_prefix).removeprefix("layers.")
            scheme = module.CompressedTensorsConfig.get_scheme_dict(
                self, layer, "model.dfly_layers." + key,
            )
            if scheme:
                w, a = scheme["weights"], scheme["input_activations"]
                if (w and a and w.type == a.type == "int" and w.strategy == "channel"
                        and self._is_dynamic_token_w8a8(w, a)):
                    return scheme
        return upstream(self, layer, layer_name)

    resolve = module.HYV4DFlyAttention._resolve_sink_backend

    @wraps(resolve)
    def resolve_backend(self, kv_cache_dtype):
        expected = _backend.get()
        if expected is None:
            return resolve(self, kv_cache_dtype)
        selected = module.HYV4MLAAttention._resolve_sink_backend(self, kv_cache_dtype)
        if selected is not expected or not expected.supports_sink():
            raise ValueError("Hy4 DFly requires the sink-enabled HCU sparse MLA backend")
        return selected

    initialize = module.HYV4DFlyModel.__init__
    make_config = cls.for_model.__func__

    @wraps(make_config)
    def for_model(cls, source, model_prefix):
        cfg = make_config(cls, source, model_prefix)
        cfg._hcu_int8 = _backend.get() is not None
        return cfg

    @wraps(initialize)
    def init(self, vllm_config, prefix):
        spec = vllm_config.speculative_config
        if not _flash_ct(spec) and (
            getattr(getattr(spec, "target_model_config", None), "quantization", None)
            != NAME
            or spec.draft_model_config.hf_config.model_type != "hy_v4_dfly"
            or hcu_env.arch_name() != "gfx938"
        ):
            return initialize(self, vllm_config, prefix)
        from hcu_adapter.infra.native_namespace import bind_native
        from hcu_adapter.kernels.vllm_sparse_flashmla_dtk import HcuSparseFlashMLABackend

        # Keep Core's per-layer identity assertion, local to this constructor.
        build = bind_native(initialize, {"HYV4AiterMLASparseBackend": HcuSparseFlashMLABackend})
        token = _backend.set(HcuSparseFlashMLABackend)
        try:
            return build(self, vllm_config, prefix)
        finally:
            _backend.reset(token)

    required = module.HYV4DFlyForCausalLM._required_weights

    @wraps(required)
    def required_weights(self):
        dtypes = required(self)
        if not getattr(self.model.quant_config, "_hcu_int8", False):
            return dtypes
        return _int8_dtypes(dtypes, dict(self.model.named_parameters()))

    module.HYV4DFlyForCausalLM._required_weights = required_weights
    cls.for_model = classmethod(for_model)
    module.HYV4DFlyModel.__init__ = init
    module.HYV4DFlyAttention._resolve_sink_backend = resolve_backend
    get_scheme._hcu_hy4_ct = True
    cls.get_scheme_dict = get_scheme


def _int8_dtypes(dtypes, parameters):
    # Core expands fused names, including deferred FFNs. Keep the same
    # mandatory keys and require INT8 only for a materialized INT8 linear.
    import torch

    for key in dtypes:
        if not key.endswith(".weight") or key + "_scale" not in dtypes:
            continue
        name = key.replace(".gate_proj.", ".gate_up_proj.").replace(
            ".up_proj.", ".gate_up_proj.",
        ).replace(".q_a_proj.", ".fused_qkv_a_proj.").replace(
            ".kv_a_proj_with_mqa.", ".fused_qkv_a_proj.",
        )
        param = parameters[key] if key in parameters else parameters[name]
        if param.dtype == torch.int8:
            dtypes[key] = torch.int8
    return dtypes


def _bind_reuse(module):
    cls = module.HYV4DFlySpeculator
    native = cls.load_draft_model
    if getattr(native, "_hcu_flash_reuse", False):
        return

    @wraps(native)
    def load(self, *args, **kwargs):
        if _flash_ct(self.vllm_config.speculative_config):
            from .models.hy_v4_flash.attention import HYV4FlashAttention

            # Only this draft uses the HCU Flash target. Core still checks
            # top-k, RoPE, sink, KV groups and physical storage aliasing.
            self.attention_cls = HYV4FlashAttention
        return native(self, *args, **kwargs)

    load._hcu_flash_reuse = True
    cls.load_draft_model = load


def install():
    if hcu_env.vllm_custom_ops_allowed():
        post_import.on_module_loaded("vllm.models.hy_v4.dfly_config", _bind_config)
        post_import.on_module_loaded("vllm.models.hy_v4.amd.dfly", _bind_draft)
        post_import.on_module_loaded("vllm.models.hy_v4.amd.dfly_speculator", _bind_reuse)
