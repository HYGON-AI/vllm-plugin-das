# SPDX-License-Identifier: Apache-2.0
"""Model-local storage for strict IPC. No changes to the Core model files."""
import threading
from contextlib import contextmanager

import torch

from .host_weights import allocate_host_weight, is_exporting_host_weights


@contextmanager
def rollback_layout_on_error(model_config):
    """Undo constructor edits before a failed attempt can be retried."""
    from .protocol import config_scopes

    # Cohere EAGLE replaces hf_config.layer_types, which need not be the
    # text config's list. Other constructors edit nested RoPE data in place.
    fields = ("layer_types", "mlp_layer_types", "mtp_layer_types",
              "mtp_mlp_layer_types", "rope_parameters", "rope_scaling", "tie_word_embeddings")
    owners, containers = {}, {}

    def remember(value):
        if not isinstance(value, (dict, list)) or id(value) in containers:
            return
        containers[id(value)] = (value, value.copy())
        for child in value.values() if isinstance(value, dict) else value:
            remember(child)

    # The checkpoint flag lives on ModelConfig, outside the HF scopes.
    scopes = [(cfg, fields) for _, cfg in config_scopes(model_config)]
    scopes.append((model_config, ("word_embeddings_untied_by_checkpoint",)))
    for cfg, names in scopes:
        attrs = cfg if isinstance(cfg, dict) else getattr(cfg, "__dict__", None)
        if attrs is None or (id(attrs), names) in owners:
            continue
        saved = {name: attrs[name] for name in names if name in attrs}
        owners[id(attrs), names] = (attrs, names, saved)
        for value in saved.values():
            remember(value)
    try:
        yield
    except BaseException:
        # Preserve aliases held by the runner, other configs and HF wrappers.
        for value, saved in containers.values():
            if isinstance(value, list):
                value[:] = saved
            else:
                for key in value.keys() - saved.keys():
                    del value[key]
                value.update(saved)
        for attrs, names, saved in owners.values():
            for name in names:
                if name in saved:
                    attrs[name] = saved[name]
                else:
                    attrs.pop(name, None)
        raise


@contextmanager
def rollback_model_on_error(vllm_config, model_config):
    """Restore layout and layer registrations together on any failed load."""
    compilation = getattr(vllm_config, "compilation_config", None)
    layers = getattr(compilation, "static_forward_context", {})
    moe = getattr(compilation, "static_all_moe_layers", [])
    previous_layers, previous_moe = layers.copy(), moe.copy()
    try:
        with rollback_layout_on_error(model_config):
            yield
    except BaseException:
        # Preserve references held by the runner and previously loaded models.
        layers.clear()
        layers.update(previous_layers)
        moe[:] = previous_moe
        raise


def _belongs_to(module, name):
    return any(cls.__name__ == name and cls.__module__.startswith("vllm.")
               for cls in type(module).__mro__)


def private_buffers(module):
    if _belongs_to(module, "Qwen4ExpQSAAttention"):
        return ("topk_indices_buffer",)
    return getattr(module, "_ipc_cache_excluded_buffers", ())


def local_tensors(model):
    """Per-rank layouts, including tied names and non-persistent shared buffers."""
    for prefix, module in model.named_modules(remove_duplicate=False):
        private = private_buffers(module)
        for kind, values in (("param", module._parameters), ("buffer", module._buffers)):
            for leaf, tensor in values.items():
                if tensor is None or (kind == "buffer" and leaf in private):
                    continue
                name = f"{prefix}.{leaf}" if prefix else leaf
                yield name, module, tensor, (kind, tuple(tensor.shape), tensor.dtype)


def quant_method_id(module):
    method = getattr(module, "quant_method", None)
    if not getattr(method, "supports_pre_processed_weights", False):
        return None
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    cls = type(method)
    if cls in (UnquantizedLinearMethod, UnquantizedEmbeddingMethod):
        return None
    return (cls.__module__, cls.__qualname__)


def packing_matches(model, model_config, *, processed):
    """Check method-specific row order that tensor shape and dtype cannot express."""
    if model_config.quantization != "slimquant_w4a8":
        return True
    from .protocol import _quant_config

    config = _quant_config(model_config)
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    for layer in model.modules():
        method = getattr(layer, "quant_method", None)
        check = getattr(method, "ipc_packing_matches", None)
        if check is not None and (not isinstance(config, dict)
                                  or not check(layer, config, processed=processed)):
            return False
    return True


def quant_layout(model):
    """Record only metadata, never retain pre-pack tensor storage."""
    return {name: (method, layout) for name, module, _, layout in local_tensors(model)
            if (method := quant_method_id(module)) is not None}


def restore_mimo_references(model):
    """Refresh non-Module consumers after Core replaces registered parameters."""
    from vllm.model_executor.models.mimo_v2 import MiMoV2Attention, MiMoV2MoE

    def mapped(previous, parameter, name):
        # Do not materialize a missing entry with empty_like or replace a
        # backend-specific transformed tensor with an incompatible raw view.
        if not (
            isinstance(parameter, torch.nn.Parameter)
            and not parameter.is_meta
            and isinstance(previous, torch.Tensor)
            and (previous is parameter or previous.is_meta)
            and previous.shape == parameter.shape
            and previous.dtype == parameter.dtype
        ):
            raise RuntimeError(f"Missing or incompatible mapped MiMo {name}")
        return parameter

    for module in model.modules():
        if isinstance(module, MiMoV2MoE):
            router = module.experts.router
            bias = module.gate.e_score_correction_bias
            if module.experts.routed_experts.e_score_correction_bias is not bias:
                raise RuntimeError("Missing mapped MiMo expert bias alias")
            router.e_score_correction_bias = mapped(
                router.e_score_correction_bias, bias, "router bias"
            )
        elif isinstance(module, MiMoV2Attention) and module.attention_sink_bias is not None:
            impl = module.attn.impl
            impl.sinks = mapped(impl.sinks, module.attention_sink_bias, "attention sink")


def restore_private_state(model, device):
    from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm

    for module in model.modules():
        # Core materializes remaining meta buffers with empty_like. Never
        # let that substitute uninitialized values for processor constants.
        if isinstance(module, FusedMMInputNorm) and (module.weight.is_meta or module.bias.is_meta):
            raise RuntimeError("Missing mapped image normalization buffers")
        if _belongs_to(module, "Qwen4ExpModel"):
            scratch = getattr(module, "_mtp_hidden_buffer", None)
            if scratch is not None and scratch.is_meta:
                module._mtp_hidden_buffer = torch.empty_like(scratch, device=device)
        if _belongs_to(module, "Qwen3VLForConditionalGeneration"):
            buffers = getattr(module, "deepstack_input_embeds", None)
            if buffers and any(buf.is_meta for buf in buffers):
                module.deepstack_input_embeds = [
                    torch.zeros_like(buf, device=device) if buf.is_meta else buf
                    for buf in buffers
                ]
        if _PLE is not None and isinstance(module, _PLE):
            module.restore_host_views()


_PLE = None
_lock = threading.RLock()


def check_ple_owner():
    if _PLE is not None:
        from vllm.models.qwen4_exp.amd import ple_layer

        resolve = getattr(ple_layer.Qwen4ExpNGramEmbedding, "_pinned_embedding_cls", None)
        if (ple_layer.Qwen4ExpPLEPinnedHostEmbedding is not _PLE
                or (resolve is not None and resolve() is not _PLE)):
            raise RuntimeError("PLE consumer changed owner")


def prepare_ple(config, model_config):
    """Only load the HCU implementation for a Qwen PLE CPU-offload recipe."""
    if not (getattr(config.engram_config, "cpu_offload", False)
            and getattr(model_config.hf_text_config, "ple_layer_ids", None)):
        return
    global _PLE
    from hcu_adapter.infra import registry
    from vllm.models.qwen4_exp.amd import ple_layer
    from vllm.models.qwen4_exp.common import ngram_embedding as embedding

    with _lock:
        if _PLE is not None:
            check_ple_owner()
            return
        original = embedding.Qwen4ExpPLEPinnedHostEmbedding
        replacement = _pinned_embedding(embedding)
        # Core and the Qwen4 compatibility constructor both resolve this
        # binding. Keep the public base class intact for isinstance checks.
        registry.replace(ple_layer, "Qwen4ExpPLEPinnedHostEmbedding", replacement,
                         namespace="hcu_preload", expected=original)
        _PLE = replacement
        check_ple_owner()


def _pinned_embedding(embedding):
    from vllm.config import get_current_vllm_config_or_none
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor as uva

    class PinnedEmbedding(embedding.Qwen4ExpPLEPinnedHostEmbedding):
        def __init__(self, *args, **kwargs):
            method = kwargs["embedding_method"]
            runtime = get_current_vllm_config_or_none()
            self._host_weight_producer = is_exporting_host_weights()
            self._host_weight_consumer = (
                runtime is not None and runtime.load_config.load_format == "ipc_cache"
                and torch.get_default_device().type == "meta"
            )
            if not (self._host_weight_producer or self._host_weight_consumer):
                super().__init__(*args, **kwargs)
                return
            if type(method) is not embedding.Qwen4ExpPLEPerRowEmbeddingMethod:
                from ..quantization.qwen4_channel_fp8 import Qwen4Bf16PleMethod

                if type(method) is not Qwen4Bf16PleMethod:
                    from .protocol import UnsupportedWeightCacheModeError

                    raise UnsupportedWeightCacheModeError("Unsupported IPC PLE storage method")
            if not embedding.is_uva_available():
                raise RuntimeError("Engram CPU offload requires UVA support")
            embedding.Qwen4ExpPLEEmbedding.__init__(self, *args, **kwargs)
            self.quant_method.supports_pre_processed_weights = True
            self._uva_weight = None if self._host_weight_consumer else uva(self.weight)
            self._prefetch_stream = None
            self._prefetch_buffer = None
            self._prefetch_alloc_lock = threading.Lock()
            self._prefetch_rows = kwargs.get("max_total_tokens", 0) * self.etp_data_parallel_size
            self._num_ngram_heads = kwargs.get("num_ngram_heads", 1)
            self._output_dim = self._num_ngram_heads * self.embedding_dim

        def allocate_embedding_weight(self, num_embeddings, embedding_dim, dtype):
            shape = (num_embeddings, embedding_dim)
            if self._host_weight_consumer:
                return torch.empty(shape, dtype=dtype, device="meta")
            if self._host_weight_producer:
                return allocate_host_weight(shape, dtype)
            return super().allocate_embedding_weight(num_embeddings, embedding_dim, dtype)

        def restore_host_views(self):
            if not self._host_weight_consumer:
                return
            if not self.weight.is_pinned():
                raise RuntimeError("IPC PLE requires pinned host storage")
            if type(self.quant_method) is embedding.Qwen4ExpPLEPerRowEmbeddingMethod:
                if not self.weight_scale.is_pinned():
                    raise RuntimeError("IPC PLE requires a pinned scale")
                self._uva_weight = uva(self.weight)
                self.quant_method._uva_weight_scale = uva(self.weight_scale)

    return PinnedEmbedding
