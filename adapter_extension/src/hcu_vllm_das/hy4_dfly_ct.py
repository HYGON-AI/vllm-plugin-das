# SPDX-License-Identifier: Apache-2.0
"""Use the upstream Hy4 DFly draft for HCU compressed-tensors checkpoints."""

from contextvars import ContextVar
from copy import copy
from functools import wraps

from hcu_adapter.infra import hcu_env, post_import

from .quantization.hy4_ct_policy import NAME

_backend = ContextVar("hy4_hcu_draft_backend", default=None)


def _adapt(upstream, cls, spec):
    target, draft = spec.target_model_config, spec.draft_model_config
    if (
        target.quantization != NAME
        or cls.target_model_type != "hy_v4"
        or hcu_env.arch_name() != "gfx938"
    ):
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
    if spec.quantization == NAME:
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
        if (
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


def install():
    if hcu_env.vllm_custom_ops_allowed():
        post_import.on_module_loaded("vllm.models.hy_v4.dfly_config", _bind_config)
        post_import.on_module_loaded("vllm.models.hy_v4.amd.dfly", _bind_draft)
