# SPDX-License-Identifier: Apache-2.0
"""Split only K3 SlimQuant mixed KDA projections at construction."""
from types import ModuleType
from functools import wraps
from ._common import KIMI_K3_KDA_MODULE, load_exact_module, require_callable

TARGET_MODULE = KIMI_K3_KDA_MODULE
PATCH_ID = "worker.op_opt.kimi_k3.mixed_kda"
TARGETS = (f"{TARGET_MODULE}._KimiGDNMergedColumnParallelLinear",
           f"{TARGET_MODULE}.KimiK3DeltaAttention.forward")
_MARKER = "_hcu_kimi_mixed_kda"


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    if getattr(target, _MARKER, False):
        return False
    original = require_callable(target, "_KimiGDNMergedColumnParallelLinear", TARGETS[0])
    from vllm_hcu.model_executor.layers.kimi_k3_mixed_precision import (
        KimiK3MixedKDAProjection, is_mixed_slimquant,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
        should_ignore_layer,
    )

    def projection(*args, **kwargs):
        config = kwargs.get("quant_config")
        if not is_mixed_slimquant(config):
            return original(*args, **kwargs)
        parent = kwargs["prefix"].removesuffix(".in_proj_qkvgfab")

        def uses_w8a8(branch):
            prefix = f"{parent}.{branch}"
            matching = dict(fused_mapping=config.packed_modules_mapping, use_fnmatch=True)
            return (not (config.ignore and should_ignore_layer(
                        prefix, ignore=config.ignore, **matching))
                    and should_ignore_layer(prefix, ignore=config.w8a8_include, **matching))

        # A mixed-precision declaration can select only MLPs or other layers.
        # Preserve the native merged layout when all three Q/K/V stay floating.
        # Partial Q/K/V quantization still reaches the split constructor's
        # explicit validation rather than silently loading INT8 into BF16.
        if not any(uses_w8a8(branch) for branch in ("q_proj", "k_proj", "v_proj")):
            return original(*args, **kwargs)
        return KimiK3MixedKDAProjection(
            *args, column_linear=target.ColumnParallelLinear,
            merged_linear=original, **kwargs)

    target._KimiGDNMergedColumnParallelLinear = projection
    # Carry the decoder's explicit norm/quant pair into the mixed projection.
    # The original forward remains the default, including every other caller.
    attention = getattr(target, "KimiK3DeltaAttention", None)
    if attention is not None:
        original_forward = attention.forward

        @wraps(original_forward)
        def forward(self, hidden_states, positions, output, x_and_scale_quanted=None):
            from ._kimi_k3_activation_quant import enabled
            if (x_and_scale_quanted is None or not enabled()
                    or not isinstance(self.in_proj_qkvgfab, KimiK3MixedKDAProjection)):
                return original_forward(self, hidden_states, positions, output)
            projected = self.in_proj_qkvgfab(
                hidden_states, x_and_scale_quanted=x_and_scale_quanted,
            )[0]
            sizes = [3 * self.local_projection_size, self.local_projection_size,
                     self.head_dim, self.local_num_heads]
            if self.in_proj_padding:
                sizes.append(self.in_proj_padding)
            mixed_qkv, g_states, f_a, beta = projected.split(sizes, dim=-1)[:4]
            g1 = self.f_b_proj(f_a)[0]
            g1 = target.rearrange(g1, "n (h d) -> 1 n h d", d=self.head_dim)
            g2 = target.rearrange(g_states, "... (h d) -> ... h d", d=self.head_dim)
            core = target.torch.empty(
                (1, hidden_states.shape[0], self.local_num_heads, self.head_dim),
                dtype=hidden_states.dtype, device=hidden_states.device,
            )
            self._forward(mixed_qkv=mixed_qkv, g1=g1, g2=g2,
                          beta=beta.unsqueeze(0), core_attn_out=core)
            output[:] = self.o_proj(target.rearrange(core, "1 n h d -> n (h d)"))[0]

        attention.forward = forward
        attention._hcu_accepts_kda_quanted = True
    setattr(target, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
