# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
"""Attention layer with FlashAttention."""

import copy
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from vllm.model_executor.layers.attention import Attention
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    canonicalize_singleton_dim_strides,
    is_quantized_kv_cache,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionType,
    MultipleOf,
)
from vllm_hcu.v1.attention.backends.fa_utils import (
    flash_attn_supports_fp8,
    flash_attn_supports_quant_query_input,
    get_flash_attn_version,
    is_fa_version_supported,
    is_flash_attn_varlen_func_available,
    requires_e4m3_stride_aware_paged_attention,
)
from vllm_hcu.v1.attention.kv_cache_layout import get_kv_cache_layout, is_hnd_layout
from vllm_hcu.platforms import envs as henvs
from vllm.v1.attention.backends.utils import (
    get_dcp_local_seq_lens,
    split_decodes_and_prefills,
)
from vllm.v1.attention.ops.dcp import (
    cp_lse_ag_out_ar,
    cp_lse_ag_out_rs,
    dcp_a2a_lse_reduce,
)
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.v1.worker.workspace import current_workspace_manager

_SWA_DECODE_ENABLED = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_HCU_SWA_DECODE", "1") == "1"
)

if _SWA_DECODE_ENABLED:
    # Import during backend initialization so Triton provider setup happens
    # before tracing/capture, while master-off never imports the provider.
    from vllm_hcu.v1.attention.backends.swa_decode import (
        can_use_swa_decode_fp8_d192,
        swa_decode_fp8_d192,
        swa_decode_fp8_d192_gate_quant,
    )
else:

    def can_use_swa_decode_fp8_d192(*args, **kwargs) -> bool:
        del args, kwargs
        return False

    def swa_decode_fp8_d192(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("SWA decode provider is disabled")

    def swa_decode_fp8_d192_gate_quant(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("SWA decode gate/quant provider is disabled")

if is_flash_attn_varlen_func_available():
    from vllm_hcu.v1.attention.backends.fa_utils import (
        flash_attn_supports_sinks,
        flash_attn_varlen_func,
        get_scheduler_metadata,
        hg_flash_attn_varlen_func,
        varlen_fwd_unified,
        can_use_paged_fp8_d192_fwd,
        paged_fp8_d192_fwd,
        reshape_and_cache_flash,
    )
import vllm.envs as envs
from vllm.config import (
    VllmConfig,
    get_current_vllm_config_or_none,
    get_layers_from_vllm_config,
)
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_group, get_pcp_group
from vllm.logger import init_logger
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.kv_cache_interface import AttentionSpec

logger = init_logger(__name__)


def _split_kv_cache(
    kv_cache: torch.Tensor,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose K/V views for HCU and official-main cache tensors."""
    if kv_cache.ndim == 5:
        if kv_cache.shape[1] == 2:
            return kv_cache.unbind(1)
        if kv_cache.shape[0] == 2:
            return kv_cache.unbind(0)
        raise ValueError(
            "HCU KV cache must have a two-entry K/V axis at dim 0 or dim 1, "
            f"got shape {tuple(kv_cache.shape)}"
        )
    if kv_cache.ndim == 4:
        if kv_cache.shape[-1] != 2 * head_size:
            raise ValueError(
                "Official fused KV cache must have 2 * head_size channels, "
                f"got shape {tuple(kv_cache.shape)} and head_size {head_size}"
            )
        return kv_cache.transpose(1, 2).split(head_size, dim=-1)
    raise ValueError(f"Unsupported KV cache shape {tuple(kv_cache.shape)}")

if TYPE_CHECKING:
    from vllm_hcu.v1.pcp_manager import PCPPlan


# Sliding-window decode (q_len <= 4) on the FP8 D192 cache through the Triton
# split-KV kernel instead of the cutlass HG prefix kernel (~4x faster, more
# accurate). VLLM_HCU_SWA_DECODE=0 restores the cutlass path. The effective
# switch is resolved above so the provider is imported only when enabled.

# The dense-QSA replacement and the mixed-batch split ship as one switch:
# VLLM_HCU_DISABLE_QSA=1 makes full-attention layers dense (see
# patch_qwen4_exp_disable_qsa) and splits mixed decode/prefill batches into
# two varlen calls, each with its own max_query_len (decode rows lead the
# reordered batch).  Varlen mode only; other modes keep their native dispatch.
_SPLIT_PD = os.environ.get("VLLM_HCU_DISABLE_QSA", "0") == "1"


def _qwen3_vl_e4m3_policy(vllm_config):
    if os.getenv("VLLM_HCU_E4M3_SEGMENTED_PREFILL") != "1":
        return False
    from vllm_hcu.platforms.hcu import get_hcu_flash_attn_mode

    from .qwen3_vl_e4m3 import enabled, is_gfx938
    from .qwen3_vl_gfx946 import native_binary as gfx946_binary

    parallel = vllm_config.parallel_config
    model = vllm_config.model_config
    return (
        enabled(model, vllm_config.cache_config.cache_dtype)
        and (model.get_num_attention_heads(parallel), model.get_num_kv_heads(parallel),
             model.get_head_size()) == (32, 8, 128)
        and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
        and get_hcu_flash_attn_mode(vllm_config) == "varlen"
        and is_hnd_layout(vllm_config.cache_config, allow_requested=True)
        and (is_gfx938() or (vllm_config.cache_config.block_size == 128 and gfx946_binary()))
    )


def _get_flash_attn_mode() -> str:
    # Lazy import avoids a platform/backend import cycle at module load time.
    from vllm_hcu.platforms.hcu import get_hcu_flash_attn_mode

    return get_hcu_flash_attn_mode()


def _select_flash_attn_varlen_func():
    if _get_flash_attn_mode() == "varlen":
        return flash_attn_varlen_func
    return hg_flash_attn_varlen_func


def _call_select_flash_attn_with_lse(**kwargs):
    if _get_flash_attn_mode() == "varlen":
        # The raw interface has two distinct LSE controls. Unpacked Q/K/V
        # consumes return_attn_probs, while paged attention consumes
        # return_softmax_lse. Request both without changing the legacy wrapper
        # contract.
        if kwargs.get("block_table") is None:
            kwargs["return_attn_probs"] = True
        else:
            # Its 64-token paged decode fast path returns only ``out`` even
            # when LSE is requested. A finite left window covering the full
            # maximum sequence is mathematically equivalent to unbounded
            # attention and selects the LSE-capable path.
            window_size = kwargs.get("window_size")
            if window_size is None or tuple(window_size) == (-1, -1):
                kwargs["window_size"] = [kwargs["max_seqlen_k"], -1]
    result = _select_flash_attn_varlen_func()(**kwargs)
    if not isinstance(result, tuple) or len(result) < 2:
        raise RuntimeError(
            "HCU native FlashAttention must return output and softmax LSE"
        )
    return result[0], result[1]


class HcuFlashAttentionBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
    ]

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        mode = _get_flash_attn_mode()
        # The gfx936/938 paged varlen and CUTLASS kernels require a 64-token
        # page, and their 64-page adapters only run for that page size. Only
        # gfx946 serves 128-token pages natively: there the adapters step aside
        # (they gate on key_cache.shape[1] == 64) and the call goes straight to
        # the vendor kernel. Admitting 128 on the older architectures would
        # bypass those adapters and reach a kernel that cannot read the layout.
        # This must also constrain sliding-window specs: those specs choose
        # their own page size from this method instead of cache_config.block_size.
        if mode in ("varlen", "cutlass"):
            from vllm_hcu.platforms.hcu import on_gfx946

            return [64, 128] if on_gfx946() else [64]
        # Sliding-window specs query this from get_kv_cache_spec, which runs
        # outside a set_current_vllm_config() context.
        vllm_config = get_current_vllm_config_or_none()
        model_config = vllm_config.model_config if vllm_config else None
        cache_config = vllm_config.cache_config if vllm_config else None
        if (
            model_config
            and cache_config
            and model_config.is_hybrid
            and (
                cache_config.mamba_ssm_cache_dtype == "float32"
                or cache_config.mamba_cache_dtype == "float32"
            )
        ):
            if mode == "classic":
                return [128]
            # NOTE(tdoublep): while in principle, FA supports
            # MultipleOf(16), these are the block sizes that do not
            # suffer from the NaN propagation problem described here:
            # https://github.com/Dao-AILab/flash-attention/issues/1974
            return [16, 32, 64, 128]
        return [MultipleOf(16)]

    forward_includes_kv_cache_update: bool = False

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        mode = _get_flash_attn_mode()
        if mode in ("varlen", "cutlass"):
            return max(default_block_size, 64)
        if mode == "classic":
            return max(default_block_size, 128)
        if current_platform.is_xpu():
            return max(default_block_size, 64)
        return super().get_preferred_block_size(default_block_size)

    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        # Every HCU flash_attn entry point takes window_size natively (the
        # paged decode kernel included), as vllm_hcu_21 relied on. Without
        # this, sliding-window layers silently fall back to TRITON_ATTN.
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        """FlashAttention supports all attention types."""
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )

    @classmethod
    def supports_per_head_quant_scales(cls) -> bool:
        fa_version = get_flash_attn_version()
        return fa_version is not None and fa_version >= 3

    @staticmethod
    def get_impl_cls() -> type["FlashAttentionImpl"]:
        return FlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["FlashAttentionMetadataBuilder"]:
        return FlashAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ):
        if block_size % 16 != 0:
            raise ValueError("Block size must be a multiple of 16.")
        return (num_blocks, 2, block_size, num_kv_heads, head_size)

    @classmethod
    def get_kv_cache_block_dim(
        cls,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> int:
        sentinel = 1234567
        shape = cls.get_kv_cache_shape(
            sentinel,
            block_size,
            num_kv_heads,
            head_size,
            cache_dtype_str=cache_dtype_str,
        )
        return shape.index(sentinel)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ):
        cache_layout = get_kv_cache_layout()
        if cache_layout == "NHD" and include_num_layers_dimension:
            return (1, 0, 2, 3, 4, 5)
        if cache_layout == "NHD":
            return (0, 1, 2, 3, 4)
        if cache_layout == "HND" and include_num_layers_dimension:
            return (1, 4, 0, 2, 3, 5)
        if cache_layout == "HND":
            return (0, 1, 3, 2, 4)
        raise ValueError(f"Unknown cache layout format {cache_layout}.")

    @staticmethod
    def get_fp8_dtype_for_flashattn(kv_cache_dtype: str) -> torch.dtype:
        if kv_cache_dtype in ("fp8", "fp8_e4m3"):
            arch = torch.cuda.get_device_properties("cuda").gcnArchName.split(":")[0]
            if arch in {"gfx92a", "gfx938", "gfx946"}:
                return torch.float8_e4m3fn
            raise ValueError(f"{kv_cache_dtype} is not supported on {arch}")
        elif kv_cache_dtype in ("fp8_e5m2"):
            return torch.float8_e5m2
        else:
            raise ValueError(f"Unrecognized FP8 dtype: {kv_cache_dtype}")

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        if head_size % 8 != 0:
            return False
        if head_size <= 256:
            return True
        if is_fa_version_supported(4):
            return head_size <= 512
        return False

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        if kv_cache_dtype is None:
            return True
        if is_quantized_kv_cache(kv_cache_dtype):
            return flash_attn_supports_fp8()
        return kv_cache_dtype in ["auto", "float16", "bfloat16"]

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        # HCU does not yet implement the complete target PrefixLM contract
        # across prefill, decode, and CUDAGraph paths.
        return False

    @classmethod
    def supports_sink(cls) -> bool:
        if not is_flash_attn_varlen_func_available():
            return False
        return flash_attn_supports_sinks()

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability >= DeviceCapability(8, 0)

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if has_sink and device_capability < DeviceCapability(9, 0):
            return "sink not supported on compute capability < 9.0"
        if use_mm_prefix:
            return (
                "mm_prefix (PrefixLM bidirectional attention) is not yet "
                "supported by the complete HCU FlashAttention runtime"
            )
        return None


@dataclass
class FlashAttentionMetadata:
    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    num_actual_tokens: int  # Number of tokens excluding padding.
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor

    # For cascade attention.
    use_cascade: bool
    common_prefix_len: int
    cu_prefix_query_lens: torch.Tensor | None
    prefix_kv_lens: torch.Tensor | None
    suffix_kv_lens: torch.Tensor | None

    # For GQA DCP
    max_dcp_context_kv_len: int | None = None
    dcp_context_kv_lens: torch.Tensor | None = None

    # Populated per step for a GQA PCP+DCP prefill.
    pcp_plan: "PCPPlan | None" = None

    # Optional aot scheduling
    scheduler_metadata: torch.Tensor | None = None
    prefix_scheduler_metadata: torch.Tensor | None = None
    max_num_splits: int = 0

    causal: bool | torch.Tensor = True

    sliding_window: tuple[int, int] | None = None

    # Decode/prefill batch split (populated only when VLLM_HCU_DISABLE_QSA=1).
    num_decodes: int = 0
    num_decode_tokens: int = 0
    decode_query_len: int = 0
    prefill_max_query_len: int = 0
    qwen3_vl_e4m3_runs: tuple = ()


def _get_sliding_window_configs(
    vllm_config: VllmConfig,
) -> set[tuple[int, int] | None]:
    """Get the set of all sliding window configs used in the model.

    Only inspects FlashAttentionImpl layers. Other backends (e.g.
    TurboQuant, MLA) use their own metadata builders and are skipped.
    """
    sliding_window_configs: set[tuple[int, int] | None] = set()
    layers = get_layers_from_vllm_config(vllm_config, Attention)
    for layer in layers.values():
        if not isinstance(layer.impl, FlashAttentionImpl):
            continue
        sliding_window_configs.add(layer.impl.sliding_window)
    return sliding_window_configs


def _maybe_symmetrize_window(
    window: tuple[int, int] | None,
    causal: bool | torch.Tensor,
) -> tuple[int, int] | None:
    """Match target vLLM's non-causal sliding-window semantics."""

    non_causal = isinstance(causal, torch.Tensor) or causal is False
    if window is not None and window[0] >= 0 and window[1] == 0 and non_causal:
        return (window[0], window[0])
    return window


def _get_native_sliding_window(
    metadata_window: tuple[int, int] | None,
    fallback_window: tuple[int, int] | None,
    causal: bool | torch.Tensor,
) -> list[int] | None:
    window = metadata_window if metadata_window is not None else fallback_window
    window = _maybe_symmetrize_window(window, causal)
    return list(window) if window is not None else None


def _validate_fp8_dcp_lse_support(
    kv_cache_dtype: str, head_size: int, num_kv_heads: int, dcp_world_size: int,
) -> None:
    if dcp_world_size > 1 and requires_e4m3_stride_aware_paged_attention(
        kv_cache_dtype, head_size, num_kv_heads,
    ):
        raise ValueError(
            "HCU FlashAttention D256/KV4 E4M3 does not support DCP: "
            "the stride-aware paged-attention kernel cannot return LSE. "
            "Use decode_context_parallel_size=1 or a supported KV cache dtype."
        )


class FlashAttentionMetadataBuilder(AttentionMetadataBuilder[FlashAttentionMetadata]):
    # FA3:
    # Supports full cudagraphs for all cases.
    #
    # FA2:
    # For FA2, a graph is captured with max_query_len=1, (which is what we
    # capture by default for num_tokens <= max_num_seqs when there is no
    # spec-decode) then these graphs will not work for mixed prefill-decode
    # (unlike FA3). This is due to special max_query_len=1 packed-GQA handling
    # in FA2.
    # In summary if we are running with spec decodes the graphs would
    # work for mixed prefill-decode and uniform-decode. But for non-spec decodes
    # the graphs would not work for mixed prefill-decode; sorta the inverse
    # of UNIFORM_SINGLE_TOKEN_DECODE.
    # There's probably a better way to describe this using `AttentionCGSupport`
    # but for now just set it to `UNIFORM_BATCH` to get use to drop down
    # to FULL_AND_PIECEWISE.
    # TODO(luka, lucas): audit FA2 as part of:
    #  https://github.com/vllm-project/vllm/issues/22945
    _cudagraph_support = (
        AttentionCGSupport.ALWAYS
        if get_flash_attn_version() == 3  or current_platform.is_rocm()
        else AttentionCGSupport.UNIFORM_BATCH
    )
    supports_update_block_table: bool = True
    supports_pcp_plan: bool = True

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: "VllmConfig",
        kv_cache_spec: "AttentionSpec",
    ) -> AttentionCGSupport:
        if vllm_config.parallel_config.prefill_context_parallel_size > 1:
            return AttentionCGSupport.NEVER
        if _qwen3_vl_e4m3_policy(vllm_config):
            # Eager prefill may change the number and type of runs. A FULL
            # Graph can only bake in the uniform decode classification.
            return AttentionCGSupport.UNIFORM_BATCH
        if _SPLIT_PD:
            from vllm_hcu.platforms.hcu import get_hcu_flash_attn_mode

            if get_hcu_flash_attn_mode(vllm_config) != "varlen":
                # Only varlen mode splits the batch; other modes keep their
                # native unsplit dispatch and their original graph support.
                return cls._cudagraph_support
            # The split boundary (num_decodes/num_decode_tokens) is host-side
            # Python state frozen at capture time, so a mixed prefill/decode
            # FULL graph would replay the captured slices for a different
            # boundary. Uniform batches (all decode) take the single-call tail
            # and stay replay-safe; mixed batches must run through PIECEWISE
            # graphs, where this forward executes eagerly per step.
            return AttentionCGSupport.UNIFORM_BATCH
        return cls._cudagraph_support

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        if getattr(vllm_config.model_config, "rswa_window", None) is not None:
            raise NotImplementedError(
                "R-SWA requires rswa_prefix_lens/rswa_window support in the "
                "HCU FlashAttention native wrapper"
            )
        _validate_fp8_dcp_lse_support(
            vllm_config.cache_config.cache_dtype,
            kv_cache_spec.head_size, kv_cache_spec.num_kv_heads,
            vllm_config.parallel_config.decode_context_parallel_size,
        )
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        if _SPLIT_PD:
            # Decode-first batch reordering gives the split a contiguous
            # decode prefix; the threshold is bumped for spec decode
            # (MTP=3 -> decode_query_len 4) by _init_reorder_batch_threshold.
            self._init_reorder_batch_threshold(
                reorder_batch_threshold=1,
                supports_spec_as_decode=True,
            )
        self.model_config = vllm_config.model_config
        self.parallel_config = vllm_config.parallel_config
        self._qwen3_vl_e4m3_enabled = _qwen3_vl_e4m3_policy(vllm_config)
        self._qwen3_vl_native_lookahead = False
        if self._qwen3_vl_e4m3_enabled:
            from .qwen3_vl_e4m3 import native_binary
            from .qwen3_vl_gfx946 import native_binary as gfx946_binary

            spec = vllm_config.speculative_config
            self._qwen3_vl_native_lookahead = (
                spec is not None and spec.method == "ngram_gpu"
                and os.getenv("HCU_VLLM_QWEN3_VL_NATIVE_LOOKAHEAD") == "1"
                and (native_binary() or gfx946_binary())
            )
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.attention_config = vllm_config.attention_config

        self.num_heads_q = self.model_config.get_num_attention_heads(
            self.parallel_config
        )
        self.num_heads_kv = self.model_config.get_num_kv_heads(self.parallel_config)
        self.kv_cache_dtype = kv_cache_spec.dtype
        self.headdim = self.model_config.get_head_size()
        self.block_size = kv_cache_spec.block_size

        self.max_num_splits = 0  # No upper bound on the number of splits.
        self.aot_schedule = get_flash_attn_version() == 3

        try:
            from vllm.distributed.parallel_state import get_dcp_group

            self.dcp_world_size = get_dcp_group().world_size
            self.dcp_rank = get_dcp_group().rank_in_group
        except AssertionError:
            # DCP might not be initialized in testing
            self.dcp_world_size = 1
            self.dcp_rank = 0

        self.cp_kv_cache_interleave_size = (
            self.parallel_config.cp_kv_cache_interleave_size
        )
        self.use_pcp = self.parallel_config.prefill_context_parallel_size > 1

        self.use_full_cuda_graph = (
            self.compilation_config.cudagraph_mode.has_full_cudagraphs()
        )
        self.max_cudagraph_size = self.compilation_config.max_cudagraph_capture_size

        if self.use_full_cuda_graph and self.aot_schedule:
            # FA3 scheduler_metadata size: 1 + round_up(batch_size, 4) * 4
            # The +1 is for the tile_count_semaphore (synchronization).
            # The 4 slots per batch element (num_prepare_batch_vectors) are:
            #   prepare_varlen + dynamic_split + sort_batches + head_swizzle
            # See: https://github.com/vllm-project/flash-attention/blob/5824e6e/hopper/flash_api.cpp#L664-L671  # noqa: E501
            max_batch_size = max(
                vllm_config.scheduler_config.max_num_seqs,
                self.max_cudagraph_size or 0,
            )
            self.scheduler_metadata = torch.zeros(
                1 + round_up(max_batch_size, 4) * 4,
                dtype=torch.int32,
                device=self.device,
            )
            # When using cuda graph, we need to set the upper bound of the
            # number of splits so that large enough intermediate buffers are
            # pre-allocated during capture.
            self.max_num_splits = (
                self.attention_config.flash_attn_max_num_splits_for_cuda_graph
            )

        if self.dcp_world_size > 1:
            max_num_reqs = vllm_config.scheduler_config.max_num_seqs * (
                2 if self.use_pcp else 1
            )
            self._dcp_context_kv_lens = torch.zeros(
                max_num_reqs,
                dtype=torch.int32,
                device=self.device,
            )

        # Sliding window size to be used with the AOT scheduler will be
        # populated on first build() call.
        self.aot_sliding_window: tuple[int, int] | None = None

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        pcp_plan: "PCPPlan | None" = None,
        *,
        _for_capture: bool = False,
    ) -> FlashAttentionMetadata:
        """
        fast_build disables AOT scheduling, used when there will be few
        iterations i.e. spec-decode
        """
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        if pcp_plan is None:
            # MTP draft decode passes the DP-padded token count while
            # query_start_loc only covers real tokens. The vendor direct-paged
            # path reshapes q to [bs, max_seqlen_q, ...], so drop the padding.
            num_actual_tokens = min(
                num_actual_tokens,
                int(common_attn_metadata.query_start_loc_cpu[num_reqs]),
            )
        max_query_len = common_attn_metadata.max_query_len
        max_seq_len = common_attn_metadata.max_seq_len
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table_tensor = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping
        causal = common_attn_metadata.causal
        if isinstance(causal, torch.Tensor):
            raise NotImplementedError(
                "Per-request causal masks require the target mask-mod API, "
                "which is not yet supported by HCU FlashAttention"
            )

        # Disable AOT schedule for spec-decode proposer (not worth the overhead)
        # and for batch invariance (schedule varies with max_seqlen_q/k).
        aot_schedule = (
            self.aot_schedule and not fast_build and not envs.VLLM_BATCH_INVARIANT
        )

        if self.aot_sliding_window is None:
            self.aot_sliding_window = (-1, -1)
            # For the AOT scheduler we need the sliding window value to be
            # constant for all layers to. We have to populate this on the first
            # build() call so the layers are constructed (cannot populate)
            # in __init__.
            if aot_schedule:
                sliding_window_configs = _get_sliding_window_configs(self.vllm_config)
                if len(sliding_window_configs) == 1:
                    sliding_window_config = sliding_window_configs.pop()
                    if sliding_window_config is not None:
                        self.aot_sliding_window = sliding_window_config
                elif len(sliding_window_configs) > 1:
                    self.aot_schedule = False
                    aot_schedule = False

        max_num_splits = 0  # 0 means use FA3's heuristics, not CG compatible
        if (
            self.use_full_cuda_graph
            and self.max_cudagraph_size is not None
            and num_actual_tokens <= self.max_cudagraph_size
        ):
            # NOTE(woosuk): Setting num_splits > 1 may increase the memory
            # usage, because the intermediate buffers of size [num_splits,
            # num_heads, num_tokens, head_size] are allocated. Therefore,
            # we only set num_splits when using cuda graphs.
            max_num_splits = self.max_num_splits

        if envs.VLLM_BATCH_INVARIANT:
            max_num_splits = 1

        def schedule(
            batch_size, cu_query_lens, max_query_len, seqlens, max_seq_len, causal
        ):
            if aot_schedule:
                cache_dtype = self.cache_config.cache_dtype
                if is_quantized_kv_cache(cache_dtype):
                    qkv_dtype = HcuFlashAttentionBackend.get_fp8_dtype_for_flashattn(
                        cache_dtype
                    )
                else:
                    qkv_dtype = self.kv_cache_dtype
                return get_scheduler_metadata(
                    batch_size=batch_size,
                    max_seqlen_q=max_query_len,
                    max_seqlen_k=max_seq_len,
                    num_heads_q=self.num_heads_q * self.dcp_world_size,
                    num_heads_kv=self.num_heads_kv,
                    headdim=self.headdim,
                    cache_seqlens=seqlens,
                    qkv_dtype=qkv_dtype,
                    cu_seqlens_q=cu_query_lens,
                    page_size=self.block_size,
                    causal=causal,
                    window_size=_maybe_symmetrize_window(
                        self.aot_sliding_window,
                        causal,
                    ),
                    num_splits=max_num_splits,
                )
            return None

        # Do not build LSE-dependent metadata for the output-only FP8 path,
        # even if a caller supplies a prefix without consulting the selector.
        if requires_e4m3_stride_aware_paged_attention(
            self.cache_config.cache_dtype, self.headdim, self.num_heads_kv,
        ):
            common_prefix_len = 0
        use_cascade = common_prefix_len > 0
        max_dcp_context_kv_len = 0
        dcp_context_kv_lens = None

        cu_prefix_query_lens = None
        prefix_kv_lens = None
        suffix_kv_lens = None
        prefix_scheduler_metadata = None

        if self.dcp_world_size > 1:
            query_lens = query_start_loc[1:] - query_start_loc[:-1]
            context_kv_lens = seq_lens - query_lens
            local_context_kv_lens = get_dcp_local_seq_lens(
                context_kv_lens,
                self.dcp_world_size,
                self.dcp_rank,
                self.cp_kv_cache_interleave_size,
            )
            self._dcp_context_kv_lens[:num_reqs] = local_context_kv_lens
            self._dcp_context_kv_lens[num_reqs:] = 0
            dcp_context_kv_lens = self._dcp_context_kv_lens[:num_reqs]

            # After DCP distribution, the maximum number of tokens for any rank is
            # ceil(L / (N * I)) * I, where L is max_seq_len, N is dcp_world_size,
            # and I is cp_kv_cache_interleave_size.
            # This eliminates GPU->CPU sync while minimizing workspace over-allocation.
            num_partitions = self.dcp_world_size * self.cp_kv_cache_interleave_size
            max_dcp_context_kv_len = (
                (max_seq_len + num_partitions - 1) // num_partitions
            ) * self.cp_kv_cache_interleave_size

            scheduler_metadata = schedule(
                batch_size=num_reqs,
                cu_query_lens=query_start_loc,
                max_query_len=max_query_len,
                seqlens=dcp_context_kv_lens,
                max_seq_len=max_dcp_context_kv_len,
                causal=False,
            )
        elif use_cascade:
            cu_prefix_query_lens = torch.tensor(
                [0, num_actual_tokens], dtype=torch.int32, device=self.device
            )
            prefix_kv_lens = torch.tensor(
                [common_prefix_len], dtype=torch.int32, device=self.device
            )
            # Use GPU tensor directly - no CPU sync needed
            suffix_kv_lens = seq_lens[:num_reqs] - common_prefix_len
            prefix_scheduler_metadata = schedule(
                batch_size=1,
                cu_query_lens=cu_prefix_query_lens,
                max_query_len=num_actual_tokens,
                seqlens=prefix_kv_lens,
                max_seq_len=common_prefix_len,
                causal=False,
            )
            scheduler_metadata = schedule(
                batch_size=num_reqs,
                cu_query_lens=query_start_loc,
                max_query_len=max_query_len,
                seqlens=suffix_kv_lens,
                max_seq_len=max_seq_len - common_prefix_len,
                causal=True,
            )
        else:
            scheduler_metadata = schedule(
                batch_size=num_reqs,
                cu_query_lens=query_start_loc,
                max_query_len=max_query_len,
                seqlens=seq_lens,
                max_seq_len=max_seq_len,
                causal=causal,
            )
        # For FA3 + full cudagraph
        if self.use_full_cuda_graph and scheduler_metadata is not None:
            n = scheduler_metadata.shape[0]
            self.scheduler_metadata[:n] = scheduler_metadata
            # NOTE(woosuk): We should zero out the rest of the scheduler
            # metadata to guarantee the correctness. Otherwise, some thread
            # blocks may use the invalid scheduler metadata and overwrite the
            # output buffer.
            self.scheduler_metadata[n:] = 0
            scheduler_metadata = self.scheduler_metadata[:n]

        num_decodes = 0
        num_decode_tokens = 0
        decode_query_len = 0
        prefill_max_query_len = 0
        if _SPLIT_PD and not use_cascade:
            num_decodes, _, num_decode_tokens, _ = split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.reorder_batch_threshold,
                require_uniform=(self.reorder_batch_threshold > 1),
            )
            if num_decodes > 0:
                query_lens_cpu = torch.diff(
                    common_attn_metadata.query_start_loc_cpu[: num_decodes + 1]
                )
                nonzero_query_lens = query_lens_cpu[query_lens_cpu > 0]
                if nonzero_query_lens.numel() > 0:
                    decode_query_len = int(nonzero_query_lens[0].item())
                    assert torch.all(nonzero_query_lens == decode_query_len)
            if num_decodes < num_reqs:
                prefill_max_query_len = int(
                    torch.diff(
                        common_attn_metadata.query_start_loc_cpu[num_decodes:]
                    ).max().item()
                )

        group_sliding_window = getattr(self.kv_cache_spec, "sliding_window", None)
        base_window = (
            (-1, -1)
            if group_sliding_window is None
            else (group_sliding_window - 1, 0)
        )
        effective_sliding_window = _maybe_symmetrize_window(base_window, causal)

        attn_metadata = FlashAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            query_start_loc=query_start_loc,
            max_seq_len=max_seq_len,
            seq_lens=seq_lens,
            block_table=block_table_tensor,
            slot_mapping=slot_mapping,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            decode_query_len=decode_query_len,
            prefill_max_query_len=prefill_max_query_len,
            max_dcp_context_kv_len=max_dcp_context_kv_len,
            dcp_context_kv_lens=dcp_context_kv_lens,
            pcp_plan=pcp_plan,
            use_cascade=use_cascade,
            common_prefix_len=common_prefix_len,
            scheduler_metadata=scheduler_metadata,
            cu_prefix_query_lens=cu_prefix_query_lens,
            prefix_kv_lens=prefix_kv_lens,
            suffix_kv_lens=suffix_kv_lens,
            prefix_scheduler_metadata=prefix_scheduler_metadata,
            max_num_splits=max_num_splits,
            causal=causal,
            sliding_window=effective_sliding_window,
        )
        if getattr(self, "_qwen3_vl_e4m3_enabled", False) and pcp_plan is None:
            from .qwen3_vl_e4m3 import plan

            attn_metadata.qwen3_vl_e4m3_runs = plan(
                attn_metadata, common_attn_metadata, capture=_for_capture,
                model_limit=self.model_config.max_model_len,
                lookahead=self._qwen3_vl_native_lookahead,
            )
        return attn_metadata

    def build_for_cudagraph_capture(self, common_attn_metadata):
        return self.build(0, common_attn_metadata, _for_capture=True)

    def update_block_table(
        self,
        metadata: FlashAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> FlashAttentionMetadata:
        new_metadata = copy.copy(metadata)
        new_metadata.block_table = blk_table
        new_metadata.slot_mapping = slot_mapping
        return new_metadata

    def use_cascade_attention(self, *args, **kwargs) -> bool:
        if requires_e4m3_stride_aware_paged_attention(
            self.cache_config.cache_dtype, self.headdim, self.num_heads_kv,
        ):
            return False
        return use_cascade_attention(*args, **kwargs)


class FlashAttentionImpl(AttentionImpl):
    can_return_lse_for_decode: bool = True
    supports_pcp: bool = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY):
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        if logits_soft_cap is None:
            # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.attn_type = attn_type
        self.vllm_flash_attn_version = get_flash_attn_version(
            requires_alibi=alibi_slopes is not None,
            head_size=head_size,
        )
        logger.info_once(
            "Using FlashAttention version %s",
            self.vllm_flash_attn_version,
        )
        # Cache the batch invariant result for use in forward passes
        self.batch_invariant_enabled = envs.VLLM_BATCH_INVARIANT

        if is_quantized_kv_cache(self.kv_cache_dtype) and not flash_attn_supports_fp8():
            raise NotImplementedError(
                "FlashAttention does not support fp8 kv-cache on this device."
            )

        self.sinks = sinks
        if self.sinks is not None:
            if not current_platform.is_rocm():
                assert flash_attn_supports_sinks(), (
                    "Sinks are only supported in FlashAttention 3"
                )
            assert self.sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                "heads in the layer"
            )

        # The upstream query quantizer emits the platform E4M3 dtype. The
        # vendor E5M2 KV reader requires compute-dtype queries instead of
        # this mixed FP8 pair; keep native E5M2 K/V storage unchanged.
        self.supports_quant_query_input = (
            self.kv_cache_dtype != "fp8_e5m2"
            and flash_attn_supports_quant_query_input()
        )

        vllm_config = get_current_vllm_config_or_none()
        self._qwen3_vl_e4m3_enabled = (
            vllm_config is not None
            and self.kv_cache_dtype == "fp8_e4m3"
            and _qwen3_vl_e4m3_policy(vllm_config)
            and self.attn_type == AttentionType.DECODER
            and (self.num_heads, self.num_kv_heads, self.head_size) == (32, 8, 128)
            and self.scale == 128**-0.5
            and self.alibi_slopes is None and self.sinks is None
            and self.sliding_window == (-1, -1) and self.logits_soft_cap == 0.0
            and max(self.pcp_world_size, self.dcp_world_size) == 1
        )
        self._qwen3_vl_gfx946 = False
        if self._qwen3_vl_e4m3_enabled:
            from . import qwen3_vl_gfx946 as gfx946
            from .qwen3_vl_e4m3 import (
                native_binary,
                padded_batches,
                register_compile_policy,
            )

            register_compile_policy()
            self._qwen3_vl_gfx946 = gfx946.native_binary()
            if not self._qwen3_vl_gfx946:
                self.supports_quant_query_input = False
            self._qwen3_vl_cache_config = vllm_config.cache_config
            self._qwen3_vl_padded_batches = (
                gfx946.native_padding_batches() if self._qwen3_vl_gfx946 else padded_batches()
            )
            self._qwen3_vl_native_binary = native_binary()
            self._qwen3_vl_q1_verification = False
            if os.getenv("VLLM_HCU_QWEN3_VL_NGRAM_V2") == "1":
                from vllm_hcu.models.qwen3_vl_ngram_v2 import requested

                self._qwen3_vl_q1_verification = self._qwen3_vl_native_binary and requested(vllm_config)
        self.can_return_lse_for_decode = not requires_e4m3_stride_aware_paged_attention(
            self.kv_cache_dtype, self.head_size, self.num_kv_heads,
        )
        configured_dcp_size = (
            vllm_config.parallel_config.decode_context_parallel_size
            if vllm_config is not None else 1
        )
        _validate_fp8_dcp_lse_support(
            self.kv_cache_dtype, self.head_size, self.num_kv_heads,
            max(self.dcp_world_size, configured_dcp_size),
        )
        dcp_a2a = (
            vllm_config is not None
            and vllm_config.parallel_config.decode_context_parallel_size > 1
            and vllm_config.parallel_config.dcp_comm_backend == "a2a"
        )
        self.use_pcp = self.pcp_world_size > 1
        if dcp_a2a:
            self.dcp_combine = dcp_a2a_lse_reduce
        elif self.use_pcp:
            self.dcp_combine = cp_lse_ag_out_ar
        else:
            self.dcp_combine = cp_lse_ag_out_rs
        if self.use_pcp and self.dcp_world_size > 1:
            raise ValueError(
                "FlashAttention PCP does not support decode context "
                "parallelism."
            )
        # Retained only for the quarantined legacy PCP+DCP helper below. No
        # supported topology writes tensors into this dictionary.
        self._pcp_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        self._dcp_dtype: torch.dtype | None = None
        if vllm_config is not None and self.dcp_world_size > 1:
            self._dcp_dtype = vllm_config.model_config.dtype

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with FlashAttention.

        Args:
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [num_blocks, 2, block_size, num_kv_heads, head_size]
                for varlen/Classic/CUTLASS.
            attn_metadata: Metadata for attention.
        Returns:
            shape = [num_tokens, num_heads * head_size]
        NOTE: FP8 quantization, flash-attn expect the size of
              {q,k,v}_descale to be (num_sequences, num_kv_heads).
              We use torch's .expand() to avoid duplicating values
        """
        assert self.vllm_flash_attn_version is not None, (
            "FlashAttention version not detected."
        )

        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for FlashAttentionImpl"
            )

        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        attn_type = self.attn_type

        # IMPORTANT!
        # NOTE(woosuk): With piece-wise CUDA graphs, this method is executed in
        # eager-mode PyTorch. Thus, we need to be careful about any CPU overhead
        # in this method. For example, `view` and `slice` (or `[:n]`) operations
        # are surprisingly slow even in the case they do not invoke any GPU ops.
        # Minimize the PyTorch ops in this method as much as possible.
        # Whenever making a change in this method, please benchmark the
        # performance to make sure it does not introduce any overhead.

        num_actual_tokens = attn_metadata.num_actual_tokens

        # Handle encoder attention differently - no KV cache needed
        if attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return self._forward_encoder_attention(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
                attn_metadata,
                layer,
            )

        # For decoder and cross-attention, use KV cache as before
        key_cache, value_cache = _split_kv_cache(kv_cache, key.shape[-1])

        # Fix degenerate strides on size-1 dims (e.g. num_kv_heads=1 with TP).
        # FA3/4 on H100+ uses TMA, which requires ≥16-byte stride alignment.
        # See vllm.utils.torch_utils.canonicalize_singleton_dim_strides.
        fixed_k = canonicalize_singleton_dim_strides(key_cache)
        fixed_v = canonicalize_singleton_dim_strides(value_cache)
        if fixed_k is not key_cache or fixed_v is not value_cache:
            logger.debug(
                "Canonicalized degenerate KV cache strides (FlashAttention): "
                "shape=%s, key strides before=%s after=%s, "
                "value strides before=%s after=%s",
                key_cache.shape,
                key_cache.stride(),
                fixed_k.stride(),
                value_cache.stride(),
                fixed_v.stride(),
            )
        key_cache, value_cache = fixed_k, fixed_v

        if is_quantized_kv_cache(self.kv_cache_dtype):
            # queries are quantized in the attention layer
            dtype = HcuFlashAttentionBackend.get_fp8_dtype_for_flashattn(
                self.kv_cache_dtype
            )
            key_cache = key_cache.view(dtype)
            value_cache = value_cache.view(dtype)

        if not attn_metadata.use_cascade:
            cu_seqlens_q = attn_metadata.query_start_loc
            seqused_k = attn_metadata.seq_lens
            max_seqlen_q = attn_metadata.max_query_len
            max_seqlen_k = attn_metadata.max_seq_len
            block_table = attn_metadata.block_table
            scheduler_metadata = attn_metadata.scheduler_metadata

            if (getattr(self, "_qwen3_vl_gfx946", False) and num_actual_tokens > 0
                    and is_hnd_layout(self._qwen3_vl_cache_config)
                    and attn_metadata.causal is True
                    and attn_metadata.sliding_window in (None, (-1, -1))
                    and 0 < max_seqlen_k <= 8192
                    and query.dtype == key_cache.dtype == value_cache.dtype == torch.float8_e4m3fn
                    and key_cache.shape[1:] == value_cache.shape[1:] == (128, 8, 128)):
                from .fa_utils import _flash_attn_varlen_func
                from .qwen3_vl_gfx946 import dispatch

                logger.info_once("Using the Qwen3-VL gfx946 E4M3 paged provider", scope="local")
                dispatch(
                    _flash_attn_varlen_func,
                    dict(
                        q=query[:num_actual_tokens], k=key_cache.transpose(1, 2),
                        v=value_cache.transpose(1, 2), out=output[:num_actual_tokens],
                        cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_seqlen_q,
                        max_seqlen_k=max_seqlen_k, seqused_k=seqused_k,
                        block_table=block_table, layout="bhsd", causal=True,
                        q_descale=layer._q_scale.reshape(1), k_descale=layer._k_scale.reshape(1),
                        v_descale=layer._v_scale.reshape(1), softmax_scale=self.scale, fa_version=2,
                    ),
                    key, value, getattr(attn_metadata, "qwen3_vl_e4m3_runs", ()),
                    padding=self._qwen3_vl_padded_batches,
                )
                return output

            if (getattr(self, "_qwen3_vl_e4m3_enabled", False) and num_actual_tokens > 0
                    and is_hnd_layout(self._qwen3_vl_cache_config)
                    and attn_metadata.causal is True
                    and attn_metadata.sliding_window in (None, (-1, -1))
                    and 0 < max_seqlen_k <= 8192
                    and query.dtype == torch.bfloat16
                    and key_cache.shape[1:] == value_cache.shape[1:] == (64, 8, 128)
                    and getattr(layer, "_k_scale_float", None)
                    == getattr(layer, "_v_scale_float", None) == 1.0):
                from .fa_utils import _flash_attn_varlen_func, run_paged_attention
                from .qwen3_vl_e4m3 import dispatch

                logger.info_once("Using the Qwen3-VL gfx938 E4M3 paged provider", scope="local")
                dispatch(
                    _flash_attn_varlen_func, run_paged_attention,
                    dict(
                        q=query[:num_actual_tokens], k=key_cache.transpose(1, 2),
                        v=value_cache.transpose(1, 2), out=output[:num_actual_tokens],
                        cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_seqlen_q,
                        max_seqlen_k=max_seqlen_k, seqused_k=seqused_k,
                        block_table=block_table, layout="bhsd", causal=True,
                        softmax_scale=self.scale, fa_version=2,
                    ),
                    key, value, getattr(attn_metadata, "qwen3_vl_e4m3_runs", ()),
                    padding=self._qwen3_vl_padded_batches, verified=self._qwen3_vl_native_binary,
                    q1_descale=layer._k_scale if self._qwen3_vl_q1_verification else None,
                )
                return output

            descale_shape = (cu_seqlens_q.shape[0] - 1, self.num_kv_heads)
            q_descale = (
                layer._q_scale.expand(descale_shape)
                if self.supports_quant_query_input
                else None
            )
            k_descale = layer._k_scale.expand(descale_shape)
            v_descale = layer._v_scale.expand(descale_shape)

            if self.dcp_world_size > 1:
                self._forward_with_dcp(
                    query,
                    key[:num_actual_tokens],
                    value[:num_actual_tokens],
                    key_cache,
                    value_cache,
                    output[:num_actual_tokens],
                    attn_metadata,
                    q_descale=q_descale,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    layer=layer,
                )
                return output

            if _SPLIT_PD and _get_flash_attn_mode() == "varlen":
                return self._forward_split_pd(
                    query,
                    key_cache,
                    value_cache,
                    output,
                    attn_metadata,
                    cu_seqlens_q,
                    seqused_k,
                    block_table,
                    q_descale,
                    k_descale,
                    v_descale,
                )
            else:
                if _SPLIT_PD:
                    # The split's raw-varlen fast path only exists in varlen
                    # mode. classic/cutlass fall back to their native kernel
                    # dispatch: routing them through the varlen interface
                    # would bypass their FP8 d192 paged paths entirely.
                    logger.warning_once(
                        "[HCU FLASH_ATTN PATH] the decode/prefill split from "
                        "VLLM_HCU_DISABLE_QSA=1 is only supported in varlen "
                        "mode; %s mode keeps its native kernel dispatch",
                        _get_flash_attn_mode(),
                    )
                sliding_window_size = _get_native_sliding_window(
                    attn_metadata.sliding_window,
                    self.sliding_window,
                    attn_metadata.causal,
                )
                if _get_flash_attn_mode() == "cutlass":
                    if (
                        layer._k_scale_float == 1.0
                        and layer._v_scale_float == 1.0
                        and can_use_paged_fp8_d192_fwd(
                            key_cache,
                            value_cache,
                            output,
                            self.alibi_slopes,
                            self.logits_soft_cap,
                            self.sinks,
                        )
                    ):
                        if (
                            _SWA_DECODE_ENABLED
                            and layer._q_scale_float == 1.0
                            and can_use_swa_decode_fp8_d192(
                                query,
                                key_cache,
                                max_seqlen_q,
                                attn_metadata.causal,
                                sliding_window_size,
                                self.sinks,
                            )
                        ):
                            logger.info_once(
                                "[HCU FLASH_ATTN PATH] swa_decode_fp8_d192 (triton split-KV)",
                                scope="local",
                            )
                            swa_decode_fp8_d192(
                                query[:num_actual_tokens],
                                key_cache,
                                value_cache,
                                output[:num_actual_tokens],
                                cu_seqlens_q,
                                seqused_k,
                                block_table,
                                self.scale,
                                sliding_window_size[0],
                            )
                            return output
                        logger.info_once(
                            "[HCU FLASH_ATTN PATH] paged_fp8_d192 (HG prefix)",
                            scope="local",
                        )
                        paged_fp8_d192_fwd(
                            query[:num_actual_tokens],
                            key_cache,
                            value_cache,
                            output[:num_actual_tokens],
                            cu_seqlens_q,
                            seqused_k,
                            block_table,
                            max_seqlen_q,
                            max_seqlen_k,
                            self.scale,
                            attn_metadata.causal,
                            sliding_window_size,
                            self.sinks,
                        )
                        return output
                    logger.info_once(
                        "[HCU FLASH_ATTN PATH] unified_flash_attn",
                        scope="local",
                    )
                    varlen_fwd_unified(
                    q=query[:num_actual_tokens],
                    k=key_cache,
                    v=value_cache,
                    cu_seqlens_q=cu_seqlens_q,
                    seqused_k=seqused_k,
                    block_table=block_table,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                    softmax_scale=self.scale,
                    causal=attn_metadata.causal,
                    softcap=self.logits_soft_cap,
                    window_size=sliding_window_size,
                    alibi_slopes=self.alibi_slopes,
                    s_aux=self.sinks,
                    out=output[:num_actual_tokens],
                    )   

                else:
                    path_name = (
                        "flash_attn_varlen"
                        if _get_flash_attn_mode() == "varlen"
                        else "classic_flash_attn"
                    )
                    logger.info_once(
                        f"[HCU FLASH_ATTN PATH] {path_name}",
                        scope="local",
                    )
                    _select_flash_attn_varlen_func()(
                        q=query[:num_actual_tokens],
                        k=key_cache,
                        v=value_cache,
                        out=output[:num_actual_tokens],
                        cu_seqlens_q=cu_seqlens_q,
                        max_seqlen_q=max_seqlen_q,
                        seqused_k=seqused_k,
                        max_seqlen_k=max_seqlen_k,
                        softmax_scale=self.scale,
                        causal=attn_metadata.causal,
                        alibi_slopes=self.alibi_slopes,
                        window_size=sliding_window_size,
                        block_table=block_table,
                        softcap=self.logits_soft_cap,
                        scheduler_metadata=scheduler_metadata,
                        fa_version=self.vllm_flash_attn_version,
                        q_descale=q_descale,
                        k_descale=k_descale,
                        v_descale=v_descale,
                        # num_splits=attn_metadata.max_num_splits,
                        s_aux=self.sinks,
                    )
                return output

        # Cascade attention (rare case).
        cascade_attention(
            output[:num_actual_tokens],
            query[:num_actual_tokens],
            key_cache,
            value_cache,
            cu_query_lens=attn_metadata.query_start_loc,
            max_query_len=attn_metadata.max_query_len,
            cu_prefix_query_lens=attn_metadata.cu_prefix_query_lens,
            prefix_kv_lens=attn_metadata.prefix_kv_lens,
            suffix_kv_lens=attn_metadata.suffix_kv_lens,
            max_kv_len=attn_metadata.max_seq_len,
            softmax_scale=self.scale,
            alibi_slopes=self.alibi_slopes,
            sliding_window=self.sliding_window,
            logits_soft_cap=self.logits_soft_cap,
            block_table=attn_metadata.block_table,
            common_prefix_len=attn_metadata.common_prefix_len,
            max_num_splits=attn_metadata.max_num_splits,
            fa_version=self.vllm_flash_attn_version,
            prefix_scheduler_metadata=attn_metadata.prefix_scheduler_metadata,
            suffix_scheduler_metadata=attn_metadata.scheduler_metadata,
            q_descale=None if current_platform.is_rocm() else layer._q_scale,
            k_descale=layer._k_scale,
            v_descale=layer._v_scale,
            s_aux=self.sinks,
        )
        return output

    def _forward_split_pd(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        cu_seqlens_q: torch.Tensor,
        seqused_k: torch.Tensor,
        block_table: torch.Tensor,
        q_descale: torch.Tensor | None,
        k_descale: torch.Tensor,
        v_descale: torch.Tensor,
    ) -> torch.Tensor:
        """Forced flash_attn_varlen with the decode/prefill batch split.

        A mixed batch's decode rows lead the reordered batch and share one
        query length, so each segment gets its own max_seqlen_q (decode rows
        are no longer inflated by the prefill's max_query_len).
        """
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_decode_tokens = attn_metadata.num_decode_tokens
        sliding_window_size = _get_native_sliding_window(
            attn_metadata.sliding_window,
            self.sliding_window,
            attn_metadata.causal,
        )
        fa_func = _select_flash_attn_varlen_func()
        common = dict(
            k=key_cache,
            v=value_cache,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            window_size=sliding_window_size,
            softcap=self.logits_soft_cap,
            fa_version=self.vllm_flash_attn_version,
            s_aux=self.sinks,
        )
        if 0 < num_decode_tokens < num_actual_tokens:
            num_decodes = attn_metadata.num_decodes
            decode_query_len = attn_metadata.decode_query_len
            # Decode rows lead the reordered batch and share one query length.
            fa_func(
                q=query[:num_decode_tokens],
                out=output[:num_decode_tokens],
                cu_seqlens_q=cu_seqlens_q[: num_decodes + 1],
                max_seqlen_q=decode_query_len,
                seqused_k=seqused_k[:num_decodes],
                max_seqlen_k=attn_metadata.max_seq_len,
                block_table=block_table[:num_decodes],
                q_descale=None if q_descale is None else q_descale[:num_decodes],
                k_descale=k_descale[:num_decodes],
                v_descale=v_descale[:num_decodes],
                **common,
            )
            # Prefill/extends follow with their own varlen layout.
            fa_func(
                q=query[num_decode_tokens:num_actual_tokens],
                out=output[num_decode_tokens:num_actual_tokens],
                cu_seqlens_q=cu_seqlens_q[num_decodes:] - num_decode_tokens,
                max_seqlen_q=attn_metadata.prefill_max_query_len,
                seqused_k=seqused_k[num_decodes:],
                max_seqlen_k=attn_metadata.max_seq_len,
                block_table=block_table[num_decodes:],
                q_descale=None if q_descale is None else q_descale[num_decodes:],
                k_descale=k_descale[num_decodes:],
                v_descale=v_descale[num_decodes:],
                **common,
            )
            logger.info_once(
                "[HCU FLASH_ATTN PATH] split_pd flash_attn_varlen "
                f"(decode {num_decodes} reqs / prefill "
                f"{num_actual_tokens - num_decode_tokens} tokens)",
                scope="local",
            )
            return output
        logger.info_once(
            "[HCU FLASH_ATTN PATH] flash_attn_varlen (split_pd)",
            scope="local",
        )
        fa_func(
            q=query[:num_actual_tokens],
            out=output[:num_actual_tokens],
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=attn_metadata.max_query_len,
            seqused_k=seqused_k,
            max_seqlen_k=attn_metadata.max_seq_len,
            block_table=block_table,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            **common,
        )
        return output

    def forward_swa_gate_quant(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        gate: torch.Tensor,
        xq: torch.Tensor,
        xs: torch.Tensor,
    ) -> bool:
        """Sliding decode with the Step5 epilogue fused into the split combine:
        writes sigmoid(gate)-scaled, per-token fp8 output (xq, xs) instead of
        the bf16 attention output. Only where forward() would take the
        swa_decode_fp8_d192 path; returns False otherwise (nothing written)."""
        if (
            attn_metadata.use_cascade
            or self.dcp_world_size > 1
            or self.attn_type != AttentionType.DECODER
            or not _SWA_DECODE_ENABLED
            or _get_flash_attn_mode() != "cutlass"
            or layer._q_scale_float != 1.0
            or layer._k_scale_float != 1.0
            or layer._v_scale_float != 1.0
            or not is_quantized_kv_cache(self.kv_cache_dtype)
        ):
            return False
        key_cache, value_cache = _split_kv_cache(kv_cache, query.shape[-1])
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)
        dtype = HcuFlashAttentionBackend.get_fp8_dtype_for_flashattn(
            self.kv_cache_dtype
        )
        key_cache = key_cache.view(dtype)
        value_cache = value_cache.view(dtype)
        sliding_window_size = _get_native_sliding_window(
            attn_metadata.sliding_window,
            self.sliding_window,
            attn_metadata.causal,
        )
        if not (
            can_use_paged_fp8_d192_fwd(
                key_cache,
                value_cache,
                gate,  # only its dtype is checked: the bf16 output it replaces
                self.alibi_slopes,
                self.logits_soft_cap,
                self.sinks,
            )
            and can_use_swa_decode_fp8_d192(
                query,
                key_cache,
                attn_metadata.max_query_len,
                attn_metadata.causal,
                sliding_window_size,
                self.sinks,
            )
        ):
            return False
        logger.info_once(
            "[HCU FLASH_ATTN PATH] swa_decode_fp8_d192 + gate/fp8 quant epilogue",
            scope="local",
        )
        swa_decode_fp8_d192_gate_quant(
            query,
            key_cache,
            value_cache,
            attn_metadata.query_start_loc,
            attn_metadata.seq_lens,
            attn_metadata.block_table,
            self.scale,
            sliding_window_size[0],
            gate,
            xq,
            xs,
        )
        return True

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return

        # Scatter write into the KV cache using slot_mapping indices.
        # No TMA kernel is invoked here, so stride canonicalization is not needed.
        key_cache, value_cache = _split_kv_cache(kv_cache, key.shape[-1])

        if (
            getattr(self, "use_pcp", False)
            and slot_mapping.shape[0] > key.shape[0]
        ):
            num_local_tokens = slot_mapping.shape[0] // self.pcp_world_size
            pcp_group = get_pcp_group()
            key = pcp_group.all_gather(
                key[:num_local_tokens].contiguous(), dim=0
            )
            value = pcp_group.all_gather(
                value[:num_local_tokens].contiguous(), dim=0
            )

        # Reshape the input keys and values and store them in the cache.
        # Skip this if sharing KV cache with an earlier attention layer.
        # NOTE(woosuk): Here, key and value are padded while slot_mapping is
        # not padded. However, we don't need to do key[:num_actual_tokens]
        # and value[:num_actual_tokens] because the reshape_and_cache_flash
        # op uses the slot_mapping's shape to determine the number of
        # actual tokens.
        reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def _forward_with_dcp(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        q_descale: torch.Tensor | None = None,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
        layer: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        assert self.vllm_flash_attn_version is not None, (
            "FlashAttention version not detected."
        )

        plan = getattr(attn_metadata, "pcp_plan", None)
        if plan is not None:
            assert layer is not None
            return self._forward_with_pcp_dcp(
                query,
                key_cache,
                value_cache,
                output,
                attn_metadata,
                layer,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
            )

        cu_seqlens_q = attn_metadata.query_start_loc
        max_seqlen_q = attn_metadata.max_query_len
        block_table = attn_metadata.block_table

        query = query.contiguous()
        query = query[: output.shape[0]]
        use_pcp = getattr(self, "use_pcp", False)
        query_across_dcp = (
            query if use_pcp else get_dcp_group().all_gather(query, dim=1)
        )
        context_sliding_window_size = _get_native_sliding_window(
            attn_metadata.sliding_window,
            self.sliding_window,
            False,
        )
        query_sliding_window_size = _get_native_sliding_window(
            attn_metadata.sliding_window,
            self.sliding_window,
            attn_metadata.causal,
        )
        n = query_across_dcp.shape[0]
        context_heads = self.num_heads if use_pcp else (
            self.num_heads * self.dcp_world_size
        )
        (dcp_context_out,) = current_workspace_manager().get_simultaneous(
            (
                (n, context_heads, self.head_size),
                self._dcp_dtype,
            ),
        )
        context_attn_out, context_lse = _call_select_flash_attn_with_lse(
            q=query_across_dcp,
            k=key_cache,
            v=value_cache,
            out=None,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            seqused_k=attn_metadata.dcp_context_kv_lens,
            max_seqlen_k=attn_metadata.max_dcp_context_kv_len,
            softmax_scale=self.scale,
            causal=False,
            alibi_slopes=self.alibi_slopes,
            window_size=context_sliding_window_size,
            block_table=block_table,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            scheduler_metadata=attn_metadata.scheduler_metadata,
            fa_version=self.vllm_flash_attn_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            # num_splits=attn_metadata.max_num_splits,
        )
        # FA returns LSE in shape [ H, B ] but DCP combine wants [ B, H ]
        context_attn_out_cor, context_lse_cor = self.dcp_combine(
            context_attn_out,
            context_lse.transpose(0, 1),
            get_dcp_group(),
            return_lse=True,
        )
        context_lse_cor = context_lse_cor.transpose(0, 1).contiguous()

        (dcp_query_out,) = current_workspace_manager().get_simultaneous(
            ((query.shape[0], self.num_heads, self.head_size), self._dcp_dtype),
        )
        query_attn_out, query_lse = _call_select_flash_attn_with_lse(
            q=query,
            k=key,
            v=value,
            out=None,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_k=cu_seqlens_q,
            max_seqlen_k=max_seqlen_q,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            window_size=query_sliding_window_size,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            fa_version=self.vllm_flash_attn_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            # num_splits=attn_metadata.max_num_splits,
        )
        assert context_attn_out_cor.shape == query_attn_out.shape
        assert context_lse_cor.shape == query_lse.shape
        merge_attn_states(
            output,
            context_attn_out_cor,
            context_lse_cor,
            query_attn_out,
            query_lse,
        )
        return output

    def _forward_with_pcp_dcp(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        layer: torch.nn.Module,
        q_descale: torch.Tensor | None = None,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Legacy PCP+DCP experiment, unreachable by supported construction.

        FlashAttentionImpl.__init__ rejects every PCP+DCP topology. This
        helper remains temporarily to keep the v0.25.1 backport diff local,
        but production code cannot populate its per-layer K/V input.
        """

        plan = attn_metadata.pcp_plan
        assert plan is not None
        num_tokens = output.shape[0]
        query = query.contiguous()
        gathered_kv = self._pcp_kv.pop(layer.layer_name, None)
        assert gathered_kv is not None, (
            "PCP+DCP step is missing write-gathered K/V for "
            f"{layer.layer_name}."
        )
        new_key = gathered_kv[0][plan.new_kv_idx]
        new_value = gathered_kv[1][plan.new_kv_idx]
        query_window = _get_native_sliding_window(
            attn_metadata.sliding_window,
            self.sliding_window,
            attn_metadata.causal,
        )

        def call_flash_with_lse(**kwargs):
            return _call_select_flash_attn_with_lse(**kwargs)

        _, new_lse = call_flash_with_lse(
            q=query[:num_tokens],
            k=new_key,
            v=new_value,
            out=output,
            cu_seqlens_q=attn_metadata.query_start_loc,
            max_seqlen_q=attn_metadata.max_query_len,
            cu_seqlens_k=plan.new_cu_kv,
            max_seqlen_k=plan.new_max_kv,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            window_size=query_window,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            fa_version=self.vllm_flash_attn_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )

        context = plan.ctx
        if context is None:
            return output
        context_query = get_pcp_group().all_gather(
            query[: context.padded_num_tokens], dim=0
        )[context.restore_idx]
        context_window = _get_native_sliding_window(
            attn_metadata.sliding_window,
            self.sliding_window,
            False,
        )
        descale_shape = (context.cu_q.shape[0] - 1, self.num_kv_heads)
        context_q_descale = (
            layer._q_scale.expand(descale_shape)
            if self.supports_quant_query_input
            else None
        )
        context_k_descale = layer._k_scale.expand(descale_shape)
        context_v_descale = layer._v_scale.expand(descale_shape)
        context_out, context_lse = call_flash_with_lse(
            q=context_query,
            k=key_cache,
            v=value_cache,
            out=None,
            cu_seqlens_q=context.cu_q,
            max_seqlen_q=context.max_q,
            seqused_k=context.ctx_lens,
            max_seqlen_k=context.max_ctx,
            softmax_scale=self.scale,
            causal=False,
            alibi_slopes=self.alibi_slopes,
            window_size=context_window,
            block_table=context.block_table,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            fa_version=self.vllm_flash_attn_version,
            q_descale=context_q_descale,
            k_descale=context_k_descale,
            v_descale=context_v_descale,
        )
        empty_context = context.ctx_cu[1:] == context.ctx_cu[:-1]
        query_lens = context.cu_q[1:] - context.cu_q[:-1]
        empty_tokens = torch.repeat_interleave(empty_context, query_lens)
        context_lse.masked_fill_(empty_tokens.unsqueeze(0), float("-inf"))
        context_out.masked_fill_(empty_tokens[:, None, None], 0.0)

        context_out, context_lse = self.dcp_combine(
            context_out,
            context_lse.transpose(0, 1),
            get_dcp_group(),
            return_lse=True,
        )
        context_lse = context_lse.transpose(0, 1).contiguous()
        context_out = context_out[context.local_idx]
        context_lse = context_lse[:, context.local_idx]
        merge_attn_states(
            output,
            context_out,
            context_lse,
            output,
            new_lse,
        )
        return output

    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        layer: torch.nn.Module,
    ) -> torch.Tensor:
        """Forward pass for encoder attention without KV cache.

        Args:
            query: shape = [num_encoder_tokens, num_heads, head_size]
            key: shape = [num_encoder_tokens, num_kv_heads, head_size]
            value: shape = [num_encoder_tokens, num_kv_heads, head_size]
            output: shape = [num_encoder_tokens, num_heads, head_size]
            attn_metadata: Encoder attention metadata
            layer: The attention layer
        """
        assert self.vllm_flash_attn_version is not None, (
            "FlashAttention version not detected."
        )

        # For encoder attention, process FP8 quantization if needed
        if is_quantized_kv_cache(self.kv_cache_dtype):
            raise NotImplementedError(
                "quantization is not supported for encoder attention"
            )

        # Use encoder-specific metadata for sequence information
        cu_seqlens_q = attn_metadata.query_start_loc
        cu_seqlens_k = attn_metadata.query_start_loc
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_query_len

        descale_shape = (
            cu_seqlens_q.shape[0] - 1,  # type: ignore[union-attr]
            self.num_kv_heads,
        )

        # Call flash attention directly on Q, K, V tensors
        sliding_window_size = _get_native_sliding_window(
            attn_metadata.sliding_window,
            self.sliding_window,
            False,
        )
        _select_flash_attn_varlen_func()(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=False,  # Encoder attention is bidirectional
            alibi_slopes=self.alibi_slopes,
            window_size=sliding_window_size,
            softcap=self.logits_soft_cap,
            fa_version=self.vllm_flash_attn_version,
            q_descale=layer._q_scale.expand(descale_shape),
            k_descale=layer._k_scale.expand(descale_shape),
            v_descale=layer._v_scale.expand(descale_shape),
            # num_splits=1 if self.batch_invariant_enabled else 0,
        )

        return output


def use_cascade_attention(
    common_prefix_len: int,
    query_lens: np.ndarray,
    num_query_heads: int,
    num_kv_heads: int,
    use_alibi: bool,
    use_sliding_window: bool,
    use_local_attention: bool,
    num_sms: int,
    dcp_world_size: int,
) -> bool:
    """Decide whether to use cascade attention.

    This function 1) checks whether cascade attention is supported with the
    given configuration, and 2) heuristically decides whether using cascade
    attention can improve performance.
    """
    # Too short common prefix. Probably not worth using cascade attention.
    # We use an arbitrary threshold of 256 tokens. TODO: Tune this threshold.
    # NOTE(woosuk): This is the common case. We should return False as soon as
    # possible to avoid any unnecessary computation.
    if common_prefix_len < 256:
        return False
    # Cascade attention is currently not supported with these variants.
    if use_alibi or use_sliding_window or use_local_attention:
        return False
    # Too few queries. Probably not worth using cascade attention.
    # We use an arbitrary threshold of 8 queries. TODO: Tune this threshold.
    num_reqs = len(query_lens)
    if num_reqs < 8:
        return False
    # disable cascade attention for DCP
    if dcp_world_size > 1:
        return False

    # Heuristics to decide whether using cascade attention is beneficial.
    # 1. When FlashDecoding is not used for normal attention, cascade attention
    #    is likely to be faster since it saves memory bandwidth.
    num_queries_per_kv = num_query_heads // num_kv_heads
    # The criteria for using FlashDecoding can be found in the following link:
    # https://github.com/vllm-project/flash-attention/blob/96266b1111111f3d11aabefaf3bacbab6a89d03c/csrc/flash_attn/flash_api.cpp#L535
    use_flash_decoding = (
        num_queries_per_kv > 1
        and not use_sliding_window
        and not use_alibi
        and np.all(query_lens == 1)
    )
    if not use_flash_decoding:
        # Use cascade attention.
        return True

    # 2. When FlashDecoding is used for normal attention, it is not clear
    #    whether cascade attention is beneficial, because FlashDecoding can
    #    launch more CTAs than cascade attention.
    #    We use a simple performance model to compare the two methods.
    #    NOTE(woosuk): The performance model is very rough and may not be
    #    accurate.
    num_tokens = num_reqs
    # NOTE(woosuk): These are default tile sizes. flash-attn might use
    # different tile sizes (e.g., 64 or 256) depending on the configuration.
    q_tile_size = 128
    kv_tile_size = 128
    num_prefix_tiles = cdiv(common_prefix_len, kv_tile_size)

    cascade_ctas = num_query_heads * cdiv(num_tokens, q_tile_size)
    cascade_waves = cdiv(cascade_ctas, num_sms)
    cascade_time = cascade_waves * num_prefix_tiles

    flash_decoding_ctas = (
        num_reqs * num_kv_heads * cdiv(num_queries_per_kv, q_tile_size)
    )
    flash_decoding_ctas *= num_prefix_tiles
    flash_decoding_time = cdiv(flash_decoding_ctas, num_sms)

    # Use cascade attention if it is faster than FlashDecoding.
    return cascade_time < flash_decoding_time


def cascade_attention(
    output: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cu_query_lens: torch.Tensor,
    max_query_len: int,
    cu_prefix_query_lens: torch.Tensor,
    prefix_kv_lens: torch.Tensor,
    suffix_kv_lens: torch.Tensor,
    max_kv_len: int,
    softmax_scale: float,
    alibi_slopes: torch.Tensor | None,
    sliding_window: tuple[int, int],
    logits_soft_cap: float,
    block_table: torch.Tensor,
    common_prefix_len: int,
    max_num_splits: int,
    fa_version: int,
    prefix_scheduler_metadata: torch.Tensor | None = None,
    suffix_scheduler_metadata: torch.Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    s_aux: torch.Tensor | None = None,
) -> torch.Tensor:
    assert alibi_slopes is None, "Cascade attention does not support ALiBi."
    # TODO: Support sliding window.
    assert sliding_window == (-1, -1), (
        "Cascade attention does not support sliding window."
    )

    num_tokens = query.shape[0]
    block_size = key_cache.shape[-3]
    assert common_prefix_len % block_size == 0
    num_common_kv_blocks = common_prefix_len // block_size
    assert num_common_kv_blocks > 0
    descale_shape = (cu_prefix_query_lens.shape[0] - 1, key_cache.shape[-2])

    # Process shared prefix.
    prefix_output, prefix_lse = _call_select_flash_attn_with_lse(
        q=query,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=cu_prefix_query_lens,
        seqused_k=prefix_kv_lens,
        max_seqlen_q=num_tokens,
        max_seqlen_k=common_prefix_len,
        softmax_scale=softmax_scale,
        causal=False,
        window_size=list(sliding_window),
        block_table=block_table[:1],
        softcap=logits_soft_cap,
        return_softmax_lse=True,
        scheduler_metadata=prefix_scheduler_metadata,
        fa_version=fa_version,
        q_descale=q_descale if q_descale is not None else None,
        k_descale=k_descale if k_descale is not None else None,
        v_descale=v_descale if v_descale is not None else None,
        # s_aux is incorporated into prefix_lse inside the GPU kernel,
        # enabling its effect during the final attention merge.
        s_aux=s_aux,
        # num_splits=1 if vllm_is_batch_invariant() else max_num_splits,
    )

    descale_shape = (cu_query_lens.shape[0] - 1, key_cache.shape[-2])

    # Process suffix per query.
    suffix_output, suffix_lse = _call_select_flash_attn_with_lse(
        q=query,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=cu_query_lens,
        seqused_k=suffix_kv_lens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len - common_prefix_len,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=list(sliding_window),
        block_table=block_table[:, num_common_kv_blocks:],
        softcap=logits_soft_cap,
        return_softmax_lse=True,
        scheduler_metadata=suffix_scheduler_metadata,
        fa_version=fa_version,
        q_descale=q_descale.expand(descale_shape) if q_descale is not None else None,
        k_descale=k_descale.expand(descale_shape) if k_descale is not None else None,
        v_descale=v_descale.expand(descale_shape) if v_descale is not None else None,
        # num_splits=1 if envs.VLLM_BATCH_INVARIANT else max_num_splits,
    )

    # Merge prefix and suffix outputs, and store the result in output.
    merge_attn_states(output, prefix_output, prefix_lse, suffix_output, suffix_lse)
