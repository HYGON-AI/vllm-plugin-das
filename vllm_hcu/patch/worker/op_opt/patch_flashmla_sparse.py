# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU sparse FlashMLA adapter selected through the official backend registry."""

from __future__ import annotations

import functools
import inspect
from types import ModuleType

from ._common import (
    PatchCompatibilityError,
    already_applied,
    load_exact_module,
    require_callable,
    require_class,
    require_exact_signature,
)

TARGET_MODULE = "vllm.v1.attention.backends.mla.flashmla_sparse"
PATCH_ID = "worker.op_opt.mla.flashmla_sparse_hcu"
TARGETS = (
    f"{TARGET_MODULE}.FlashMLASparseMetadataBuilder.build",
    f"{TARGET_MODULE}.FlashMLASparseImpl._fp8_flash_mla_kernel",
    f"{TARGET_MODULE}.FlashMLASparseImpl._bf16_flash_mla_kernel",
    f"{TARGET_MODULE}.FlashMLASparseMetadataBuilder._build_fp8_separate_prefill_decode",
    f"{TARGET_MODULE}.FlashMLASparseMetadataBuilder.__init__",
)
_MARKER = "_vllm_hcu_flashmla_sparse_applied"
_WRAPPER = "_vllm_hcu_flashmla_sparse_wrapper"
_HYV4_DCP_DP4_TOPOLOGY = (2, 2, 1, 1, 4)
_DCP_MIXED_BATCH_REJECTION = (
    "DCP for FlashMLA sparse is only supported on the mixed-batch fp8 path"
)


def _is_hyv4_dcp_dp4_config(vllm_config: object | None) -> bool:
    if vllm_config is None:
        return False
    model_config = getattr(vllm_config, "model_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    cache_config = getattr(vllm_config, "cache_config", None)
    if model_config is None or parallel_config is None or cache_config is None:
        return False
    topology = (
        int(parallel_config.tensor_parallel_size),
        int(parallel_config.decode_context_parallel_size),
        int(parallel_config.prefill_context_parallel_size),
        int(parallel_config.pipeline_parallel_size),
        int(parallel_config.data_parallel_size),
    )
    return (
        model_config.architectures == ["HYV4ForCausalLM"]
        and topology == _HYV4_DCP_DP4_TOPOLOGY
        and parallel_config.enable_expert_parallel
        and cache_config.cache_dtype in {"fp8_e4m3", "fp8_ds_mla"}
    )


def apply_to_module(module: ModuleType) -> bool:
    flash = load_exact_module(TARGET_MODULE, module)
    builder_cls = require_class(flash, "FlashMLASparseMetadataBuilder", f"{TARGET_MODULE}.FlashMLASparseMetadataBuilder")
    impl_cls = require_class(flash, "FlashMLASparseImpl", f"{TARGET_MODULE}.FlashMLASparseImpl")
    wrapped = (
        (builder_cls, "__init__", TARGETS[4], _WRAPPER),
        (builder_cls, "build", TARGETS[0], _WRAPPER),
        (impl_cls, "_fp8_flash_mla_kernel", TARGETS[1], _WRAPPER),
        (impl_cls, "_bf16_flash_mla_kernel", TARGETS[2], _WRAPPER),
    )
    if already_applied(flash, _MARKER, wrapped):
        return False
    builder_init = require_callable(builder_cls, "__init__", TARGETS[4])
    require_exact_signature(
        builder_init,
        TARGETS[4],
        positional=(
            "self",
            "kv_cache_spec",
            "layer_names",
            "vllm_config",
            "device",
        ),
    )
    build = require_callable(builder_cls, "build", TARGETS[0])
    require_exact_signature(
        build, TARGETS[0],
        positional=("self", "common_prefix_len", "common_attn_metadata", "fast_build"),
        defaults={"fast_build": False},
    )
    fp8 = require_callable(impl_cls, "_fp8_flash_mla_kernel", TARGETS[1])
    require_exact_signature(
        fp8, TARGETS[1],
        positional=("self", "q", "kv_c_and_k_pe_cache", "topk_indices", "kernel_metadata"),
        optional_positional={"topk_length": None},
    )
    fp8_has_topk_length = "topk_length" in inspect.signature(fp8).parameters
    bf16 = require_callable(impl_cls, "_bf16_flash_mla_kernel", TARGETS[2])
    require_exact_signature(
        bf16, TARGETS[2],
        positional=(
            "self",
            "q",
            "kv_c_and_k_pe_cache",
            "topk_indices",
            "topk_length",
            "actual_num_heads",
        ),
        defaults={"topk_length": None, "actual_num_heads": None},
        optional_positional={"out": None},
    )
    bf16_has_out = "out" in inspect.signature(bf16).parameters
    build_fp8_separate_prefill_decode = require_callable(
        builder_cls, "_build_fp8_separate_prefill_decode", TARGETS[3]
    )
    require_exact_signature(
        build_fp8_separate_prefill_decode,
        TARGETS[3],
        positional=("self", "common_attn_metadata", "metadata"),
    )

    # Validate and collect every replacement before mutating the target module.
    from vllm_hcu.v1.attention.ops import flashmla as hcu_flashmla

    hcu_bindings = {}
    for name in (
        "FlashMLASchedMeta",
        "flash_mla_sparse_fwd",
        "flash_mla_with_kvcache",
        "get_mla_metadata",
    ):
        value = getattr(hcu_flashmla, name, None)
        if value is None:
            raise RuntimeError(
                f"required HCU FlashMLA symbol {name} is unavailable"
            )
        hcu_bindings[name] = value

    @functools.wraps(builder_init)
    def hcu_builder_init(self, *args, **kwargs):
        vllm_config = kwargs.get("vllm_config")
        if vllm_config is None and len(args) >= 3:
            vllm_config = args[2]
        try:
            return builder_init(self, *args, **kwargs)
        except NotImplementedError as error:
            if (
                not _is_hyv4_dcp_dp4_config(vllm_config)
                or not str(error).startswith(_DCP_MIXED_BATCH_REJECTION)
            ):
                raise

            required_state = (
                "num_heads",
                "fp8_decode_padded_heads",
                "fp8_use_mixed_batch",
            )
            missing_state = [
                name for name in required_state if not hasattr(self, name)
            ]
            if missing_state:
                raise PatchCompatibilityError(
                    "FlashMLA sparse DCP head-boundary rejection moved before "
                    "required builder initialization: "
                    f"missing {missing_state}"
                ) from error

            parallel_config = vllm_config.parallel_config
            gathered_num_heads = (
                self.num_heads
                * int(parallel_config.decode_context_parallel_size)
            )
            gathered_padded_heads = (
                impl_cls._compute_fp8_decode_padded_heads(
                    gathered_num_heads
                )
            )
            if self.fp8_decode_padded_heads != gathered_padded_heads:
                raise NotImplementedError(
                    "HY V4 DCP2+DP4 requires local and gathered query heads "
                    "to share one FP8 decode kernel envelope; got "
                    f"{self.num_heads} local heads padded to "
                    f"{self.fp8_decode_padded_heads} and "
                    f"{gathered_num_heads} gathered heads padded to "
                    f"{gathered_padded_heads}."
                ) from error
            self.fp8_use_mixed_batch = True

    @functools.wraps(build)
    def hcu_build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        result = build(self, common_prefix_len, common_attn_metadata, fast_build)
        from vllm_hcu.platforms import envs as henvs
        from vllm_hcu.model_executor.layers.attention.pcp import (
            effective_pcp_world_size,
        )

        vllm_config = getattr(self, "vllm_config", None)
        if vllm_config is None:
            pcp_world_size = int(
                getattr(common_attn_metadata, "pcp_world_size", 1)
            )
            cp_kv_cache_interleave_size = int(
                getattr(
                    common_attn_metadata,
                    "cp_kv_cache_interleave_size",
                    1,
                )
            )
        else:
            parallel_config = getattr(vllm_config, "parallel_config", None)
            pcp_world_size = getattr(
                parallel_config,
                "prefill_context_parallel_size",
                None,
            )
            if pcp_world_size is None:
                raise PatchCompatibilityError(
                    "required vLLM 0.25.1 prefill_context_parallel_size "
                    "is missing from sparse MLA metadata builder"
                )
            pcp_world_size = int(pcp_world_size)
            cp_kv_cache_interleave_size = getattr(
                parallel_config,
                "cp_kv_cache_interleave_size",
                None,
            )
            if cp_kv_cache_interleave_size is None:
                raise PatchCompatibilityError(
                    "required vLLM 0.25.1 cp_kv_cache_interleave_size "
                    "is missing from sparse MLA metadata builder"
                )
            cp_kv_cache_interleave_size = int(cp_kv_cache_interleave_size)
        pcp_world_size = effective_pcp_world_size(pcp_world_size)
        if (
            not henvs.VLLM_HCU_USE_FP8_MIXED_BATCH
            and not _is_hyv4_dcp_dp4_config(vllm_config)
            and not getattr(
                self, "_vllm_hcu_fp8_mixed_batch_required", False
            )
        ):
            if getattr(result, "fp8_use_mixed_batch", False):
                result.fp8_extra_metadata = build_fp8_separate_prefill_decode(
                    self,
                    common_attn_metadata,
                    result,
                )
                result.fp8_use_mixed_batch = False
        result.num_kv_actual_tokens = getattr(
            common_attn_metadata,
            "num_kv_actual_tokens",
            common_attn_metadata.num_actual_tokens,
        )
        result.pcp_world_size = pcp_world_size
        result.cp_kv_cache_interleave_size = cp_kv_cache_interleave_size
        return result

    @functools.wraps(fp8)
    def hcu_fp8(
        self, q, kv_c_and_k_pe_cache, topk_indices, kernel_metadata,
        topk_length=None,
    ):
        # Keep the wheel's five-argument call intact; the aligned ABI also
        # carries a per-call top-k bound, including on the non-ROCm path.
        options = (
            {"topk_length": topk_length}
            if fp8_has_topk_length or topk_length is not None else {}
        )
        if not flash.current_platform.is_rocm():
            return fp8(
                self, q, kv_c_and_k_pe_cache, topk_indices, kernel_metadata,
                **options,
            )
        # K3.1 at TP4 leaves 96/4=24 q heads per rank, but the FP8 sparse
        # decode kernel only accepts h_q in {64, 128}.  Upstream
        # _fp8_flash_mla_kernel zero-pads q for this reason; restore that
        # step here (Softmax is per-head, so padded heads only produce
        # discarded outputs and slicing back is lossless).
        actual_num_heads = q.size(-2)
        padded_num_heads = getattr(
            self, "fp8_decode_padded_heads", None
        ) or (64 if actual_num_heads < 64 else 128)
        if actual_num_heads != padded_num_heads:
            q_padded = flash.torch.zeros(
                *q.shape[:-2],
                padded_num_heads,
                q.shape[-1],
                dtype=q.dtype,
                device=q.device,
            )
            q_padded[..., :actual_num_heads, :] = q
            q = q_padded
        out, lse = flash.flash_mla_with_kvcache(
            q=q,
            k_cache=kv_c_and_k_pe_cache.view(flash.torch.uint8).unsqueeze(-2),
            block_table=kernel_metadata.dummy_block_table,
            head_dim_v=512,
            cache_seqlens=kernel_metadata.cache_lens,
            # As in the aligned method, a changed top-k bound needs its own
            # scheduler rather than the metadata shared by unbounded calls.
            tile_scheduler_metadata=(
                kernel_metadata.scheduler_metadata if topk_length is None
                else flash.get_mla_metadata()[0]
            ),
            is_fp8_kvcache=True,
            indices=topk_indices,
            softmax_scale=self.softmax_scale,
            **options,
        )
        if out is not None:
            out = out[..., :actual_num_heads, :]
        if lse is not None:
            lse = lse[..., :actual_num_heads, :]
        return out, lse

    @functools.wraps(bf16)
    def hcu_bf16(
        self,
        q,
        kv_c_and_k_pe_cache,
        topk_indices,
        topk_length=None,
        actual_num_heads=None,
        out=None,
    ):
        if not flash.current_platform.is_rocm():
            options = {"out": out} if bf16_has_out or out is not None else {}
            return bf16(
                self,
                q,
                kv_c_and_k_pe_cache,
                topk_indices,
                topk_length,
                actual_num_heads,
                **options,
            )
        if actual_num_heads is None:
            actual_num_heads = q.shape[1]
        num_tokens = q.shape[0]
        cache = kv_c_and_k_pe_cache.view(-1, 1, kv_c_and_k_pe_cache.shape[-1])
        indices = topk_indices.view(num_tokens, 1, -1)
        output, _, lse = flash.flash_mla_sparse_fwd(
            q,
            cache,
            indices,
            self.softmax_scale,
            topk_length=topk_length,
        )
        # The deployed HCU operator returns an allocated tensor. Honor the
        # aligned caller's output buffer, as its flashmla_compat adapter does.
        if out is not None:
            target = out[:output.shape[0], :output.shape[1], :output.shape[2]]
            if (
                target.shape != output.shape or target.dtype != output.dtype
                or target.device != output.device
            ):
                raise ValueError(
                    "HiSparse sparse-prefill output buffer geometry differs "
                    "from the kernel output"
                )
            target.copy_(output)
            output = target
        return output[:, :actual_num_heads, :], lse[:, :actual_num_heads]

    for function in (hcu_builder_init, hcu_build, hcu_fp8, hcu_bf16):
        setattr(function, _WRAPPER, True)
    # Apply all target mutations only after validation and wrapper construction.
    # The official backend class remains registered and no module alias is used.
    for name, value in hcu_bindings.items():
        setattr(flash, name, value)
    setattr(builder_cls, "_vllm_hcu_original_init", builder_init)
    setattr(builder_cls, "_vllm_hcu_original_build", build)
    setattr(impl_cls, "_vllm_hcu_original_fp8_kernel", fp8)
    setattr(impl_cls, "_vllm_hcu_original_bf16_kernel", bf16)
    setattr(builder_cls, "__init__", hcu_builder_init)
    setattr(builder_cls, "build", hcu_build)
    setattr(impl_cls, "_fp8_flash_mla_kernel", hcu_fp8)
    setattr(impl_cls, "_bf16_flash_mla_kernel", hcu_bf16)
    setattr(flash, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))


__all__ = ["PATCH_ID", "TARGET_MODULE", "TARGETS", "apply", "apply_to_module"]
