# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp HCU auxiliary taps for vLLM 0.33 (vllm-project/vllm#72364).

Keep the 0.33 decoder and its lazy HC combine for all uncaptured blocks.
Only selected hc_mix blocks need to expose an additional return value.
"""

import os
from collections.abc import Mapping
from functools import wraps
from hashlib import sha256

import torch

_METHODS = ("dflash", "dspark", "extract_hidden_states")
_QWEN4 = ("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text")


def _source(spec):
    draft = getattr(spec.draft_model_config, "hf_config", None)
    source = getattr(draft, "aux_hidden_state", None)
    if spec.method != "extract_hidden_states":
        # 0.33 forwards callable HF overrides but drops dictionaries. Only
        # propagate the draft tap, never target dimensions or context length.
        overrides = getattr(spec.target_model_config, "hf_overrides", None)
        if isinstance(overrides, Mapping):
            nested = overrides.get("text_config", {})
            if isinstance(nested, Mapping):
                source = nested.get("aux_hidden_state", source)
            source = overrides.get("aux_hidden_state", source)
    from .dspine2 import is_dspine2

    if is_dspine2(spec):
        if source not in (None, "hc_mix"):
            raise ValueError("Qwen4 DSpine2 requires hc_mix")
        return "hc_mix"
    dc = getattr(draft, "dflash_config", None) or {}
    if (
        spec.method == "dflash"
        and dc.get("use_hc")
        and dc.get("mtp_prefix")
        and dc.get("target_hidden_source") == "post_next_hc_mix"
        and source is None
    ):
        # Explicit tap in the original two-stage Qwen4 DMTP checkpoint.
        return "hc_mix"
    if source not in ("hc_mean", "hc_mix"):
        raise ValueError(
            "Qwen4Exp requires draft aux_hidden_state='hc_mean' or 'hc_mix'. "
            "For DFlash/DSpark set it in the draft or pass --hf-overrides."
        )
    return source


def _install_config():
    from vllm.config.speculative import SpeculativeConfig
    from vllm.model_executor.models.config import (
        Qwen4ExpForConditionalGenerationConfig as Config,
    )
    from vllm.platforms import current_platform

    from .qwen4_dmtp import _has_native_mtp_prefix

    original = Config.verify_and_update_config
    if getattr(original, "_hcu_qwen4_aux", False):
        return

    @wraps(original)
    def verify(vllm_config):
        spec = vllm_config.speculative_config
        if getattr(spec, "method", None) not in _METHODS or not (
            current_platform.is_rocm() and current_platform.device_name == "hcu"
        ):
            return original(vllm_config)
        if vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise ValueError("Qwen4Exp auxiliary hidden states require PP=1")
        if (
            _has_native_mtp_prefix(spec)
            and vllm_config.cache_config.enable_prefix_caching
            and spec.disable_eagle_block_drop
        ):
            raise ValueError(
                "Qwen4 DMTP prefix caching requires disable_eagle_block_drop=False"
            )
        from . import dspine2

        if dspine2.is_dspine2(spec):
            dspine2.validate(vllm_config, configuring=True)
        source = _source(spec)
        spec.draft_model_config.hf_config.aux_hidden_state = source
        # 0.33 checks a fixed method allowlist after PLE, QSA and MRoPE.
        # Run all those checks without bypassing the rest of verification.
        vllm_config.speculative_config = None
        try:
            original(vllm_config)
        finally:
            vllm_config.speculative_config = spec
        dp2 = os.getenv("VLLM_HCU_GDN_REPLAY_DP2") == "1"
        if dp2 or getattr(getattr(vllm_config, "cache_config", None), "use_replayssm", False):
            from .qwen4_gdn_replay import configure

            configure(vllm_config, dp2=dp2)

    compute_hash = SpeculativeConfig.compute_hash

    @wraps(compute_hash)
    def aux_hash(self):
        base = compute_hash(self)
        target = getattr(getattr(self, "target_model_config", None), "hf_config", None)
        if (
            self.method not in _METHODS
            or getattr(target, "model_type", None) not in _QWEN4
        ):
            return base
        draft = self.draft_model_config.hf_config
        layers = (getattr(draft, "dflash_config", None) or {}).get("target_layer_ids")
        dspark = getattr(draft, "dspark_target_layer_ids", None)
        native_dmtp = _has_native_mtp_prefix(self)
        key = (base, "hcu-qwen4-aux-v4", _source(self), layers, dspark, native_dmtp)
        # Keep the caller's additional_config (including SupportsHash) intact.
        if getattr(self, "_hcu_qwen4_replay", False):
            key += ("hcu-qwen4-gdn-replay-v1",)
        if getattr(self, "_hcu_qwen4_replay_dp2", False):
            key += ("hcu-qwen4-gdn-replay-dp2-v1",)
        if getattr(self, "_hcu_dspine_replay7", False):
            key += ("hcu-dspine-replay7-v1",)
        return sha256(repr(key).encode()).hexdigest()

    verify._hcu_qwen4_aux = True
    Config.verify_and_update_config = staticmethod(verify)
    SpeculativeConfig.compute_hash = aux_hash


def _mixed_layer(
    self,
    hidden_states,
    prev_block_output,
    prev_injection,
    positions,
    *,
    input_ids,
    query_start_loc,
    ngram_context,
):
    # Adapted from Qwen4ExpDecoderLayer.forward. Capture before the SP gather
    # and after PLE. Re-running the mixer would duplicate PLE and HC work.
    from vllm.models.qwen4_exp.amd.model import (
        _QSA_LAYER_TYPES,
        sp_all_gather,
        sp_reduce_scatter,
        sp_shard,
    )

    attn_hc = self.attn_hyper_connection
    if self.ple is not None:
        # PLE adds directly to the multi-stream state, so pending HC state
        # must be materialized before the addition.
        if prev_block_output is not None and prev_injection is not None:
            hidden_states = attn_hc.combine(
                hidden_states, prev_block_output, prev_injection
            )
            prev_block_output = prev_injection = None

        if input_ids is None or query_start_loc is None or ngram_context is None:
            raise RuntimeError("PLE inputs were not prepared")
        hidden_states = self.ple(
            hidden_states,
            input_ids,
            query_start_loc,
            ngram_context,
        )

    # Fuse a pending combine with this HC module's mix when possible.
    if prev_block_output is not None and prev_injection is not None:
        hidden_states, block_input, injection = attn_hc.combine_and_mix(
            hidden_states, prev_block_output, prev_injection
        )
    else:
        hidden_states, block_input, injection = attn_hc.mix(hidden_states)

    captured = block_input
    if self.use_hc_sequence_parallel:
        # Positions retain the full token axis for both text and MRoPE inputs.
        block_input = sp_all_gather(block_input)[: positions.shape[-1]]
    if self.layer_type == "linear_attention":
        attn_out = self.linear_attn(hidden_states=block_input)
    elif self.layer_type in _QSA_LAYER_TYPES:
        attn_out = self.self_attn(
            hidden_states=block_input,
            positions=positions,
        )
    else:
        raise ValueError("Invalid layer_type")

    mlp_hc = self.mlp_hyper_connection
    if self.use_hc_sequence_parallel:
        attn_out = sp_reduce_scatter(attn_out)
    hidden_states, block_input, injection = mlp_hc.combine_and_mix(
        hidden_states, attn_out, injection
    )
    if self.use_sequence_parallel:
        # MoE consumes local tokens and returns complete local outputs.
        mlp_out = self.mlp(block_input, already_sequence_parallel=True)
    else:
        if self.use_hc_sequence_parallel:
            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        mlp_out = self.mlp(block_input)
        if self.use_hc_sequence_parallel:
            reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
            # Only sum partial outputs. Reduced outputs already include all ranks.
            mlp_out = sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
    return hidden_states, mlp_out, injection, captured


def _forward(
    self,
    input_ids,
    positions,
    intermediate_tensors=None,
    inputs_embeds=None,
    query_start_loc=None,
    ngram_context=None,
    deepstack_input_embeds=None,
):
    selected = self._aux_hidden_state_layers
    if not selected:
        return self._hcu_pre_dmtp_forward(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
        )

    from vllm.models.qwen4_exp.amd.model import sp_all_gather, sp_shard

    if intermediate_tensors is not None:
        raise ValueError("Qwen4Exp auxiliary hidden states require PP=1")
    x = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
    sp = self.use_hc_sequence_parallel
    if sp:
        x = sp_shard(x)
    count, width = self.config.hc_count, self.config.hidden_size
    hidden = x.repeat(1, count)
    mixed = self._hcu_aux_source == "hc_mix"
    taps = {}
    if not mixed and 0 in selected:
        taps[0] = hidden.unflatten(-1, (count, width)).mean(dim=1)

    pending = injection = None
    for idx, layer in enumerate(self.layers):
        args = {
            "hidden_states": hidden,
            "prev_block_output": pending,
            "prev_injection": injection,
            "positions": positions,
            "input_ids": input_ids,
            "query_start_loc": query_start_loc,
            "ngram_context": ngram_context,
        }
        if mixed and idx in selected:
            # Enter the module so Core can wait for weights and prefetch the
            # next decoder around this computation, just as for untapped layers.
            hidden, pending, injection, taps[idx] = layer(_hcu_capture_mix=True, **args)
        else:
            hidden, pending, injection = layer(**args)

        deepstack = deepstack_input_embeds is not None and idx < len(
            deepstack_input_embeds
        )
        capture_mean = not mixed and idx + 1 in selected
        if deepstack or capture_mean:
            hidden = layer.mlp_hyper_connection.combine(hidden, pending, injection)
            pending = injection = None
            if deepstack:
                extra = deepstack_input_embeds[f"deepstack_input_embeds_{idx}"]
                if sp:
                    extra = sp_shard(extra)
                hidden = hidden + extra.repeat(1, count)
            if capture_mean:
                taps[idx + 1] = hidden.unflatten(-1, (count, width)).mean(dim=1)

    final = self.hyper_connection_mixer
    if pending is None:
        multi, sample, _ = final.mix(hidden)
    else:
        multi, sample, _ = final.combine_and_mix(hidden, pending, injection)
    if mixed and len(self.layers) in selected:
        taps[len(self.layers)] = sample
    aux = [taps[i] for i in selected]
    mtp_buffer = getattr(self, "_mtp_hidden_buffer", None)
    if sp:
        streams = [sample, *aux]
        if mtp_buffer is not None:
            streams.append(multi)
        packed = sp_all_gather(torch.cat(streams, dim=-1))[: positions.shape[-1]]
        sample, *aux = packed.split([x.shape[-1] for x in streams], dim=-1)
        if mtp_buffer is not None:
            multi = aux.pop()
        sample = sample.contiguous()
    # Native MTP reads the pre-mixer HC streams even when DFlash consumes taps.
    if mtp_buffer is not None:
        mtp_buffer[: multi.shape[0]].copy_(multi)
    return sample, aux


def _set_layers(self, layers):
    inner = getattr(self, "language_model", self).model
    if any(i < 0 or i > len(inner.layers) for i in layers):
        raise ValueError(f"Invalid Qwen4Exp auxiliary layer boundaries: {layers}")
    inner._aux_hidden_state_layers = tuple(layers)


def _get_layers(self):
    return getattr(self, "language_model", self).model._aux_hidden_state_layers


def _install_model():
    from vllm.model_executor.models.interfaces import SupportsEagle3
    from vllm.models.qwen4_exp.amd.model import (
        Qwen4ExpDecoderLayer,
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
        Qwen4ExpModel,
    )

    from .qwen4_dmtp import _has_native_mtp_prefix

    if getattr(Qwen4ExpModel, "_hcu_qwen4_dmtp_aux_patched", False):
        return
    original_init = Qwen4ExpModel.__init__
    original_decoder = Qwen4ExpDecoderLayer.forward

    @wraps(original_decoder)
    def decoder(self, *args, _hcu_capture_mix=False, **kwargs):
        if _hcu_capture_mix:
            return _mixed_layer(self, *args, **kwargs)
        return original_decoder(self, *args, **kwargs)

    def default_layers(self):
        inner = getattr(self, "language_model", self).model
        if getattr(inner, "_hcu_native_dmtp", False):
            n = len(inner.layers)
            # Legacy hc_mix had no capture sink at zero, so the first FC
            # feature was the final mixer output (boundary n). Keep this
            # ordering local to the default, never remap explicit layers.
            first = n if inner._hcu_aux_source == "hc_mix" else 0
            return (first, n // 4, n // 2, (3 * n) // 4, n - 1)
        return SupportsEagle3.get_eagle3_default_aux_hidden_state_layers(self)

    @wraps(original_init)
    def init(self, *args, **kwargs):
        config = kwargs.get("vllm_config")
        spec = getattr(config, "speculative_config", None)
        if getattr(spec, "method", None) in _METHODS:
            self._hcu_aux_source = _source(spec)
            self._hcu_native_dmtp = _has_native_mtp_prefix(spec)
        original_init(self, *args, **kwargs)

    Qwen4ExpDecoderLayer.forward = decoder
    Qwen4ExpModel.__init__ = init
    Qwen4ExpModel._aux_hidden_state_layers = ()
    Qwen4ExpModel.supports_aux_hidden_states_over_pp = False
    # Preserve PLE prefetch as the outer wrapper in either registration order.
    attr = (
        "_hcu_pre_ple_forward"
        if hasattr(Qwen4ExpModel, "_hcu_pre_ple_forward")
        else "forward"
    )
    Qwen4ExpModel._hcu_pre_dmtp_forward = getattr(Qwen4ExpModel, attr)
    setattr(Qwen4ExpModel, attr, _forward)
    Qwen4ExpModel._hcu_qwen4_dmtp_aux_patched = True
    for cls in (Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration):
        cls.supports_eagle3 = True
        cls.set_aux_hidden_state_layers = _set_layers
        cls.get_eagle3_aux_hidden_state_layers = _get_layers
        cls.get_eagle3_default_aux_hidden_state_layers = default_layers


def install():
    _install_config()
    _install_model()
    from .qwen4_gdn_replay import install

    install()
