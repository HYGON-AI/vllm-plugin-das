# SPDX-License-Identifier: Apache-2.0
"""HCU fused HIP kernel integrations for Qwen4-35B-A3B (gfx936)."""

from __future__ import annotations

import functools
import logging
import os
import sys
from importlib import import_module

import torch

from .environment import qwen4_optional_ops_enabled

try:  # route through vLLM's handler so install receipts land in serve.log
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover - vLLM always importable in production
    logger = logging.getLogger(__name__)

_NEW_KERNEL_ROOT = "/jsyadmin/guanyu/qwen4-35b-a3b/new_kernel"


@functools.lru_cache(maxsize=1)
def _load_moe_shared_expert():
    if os.environ.get("VLLM_HCU_QWEN4_FUSED_SHARED_EXPERT", "1") == "0":
        return None
    kdir = os.environ.get(
        "VLLM_HCU_SHARED_EXPERT_DIR",
        os.path.join(_NEW_KERNEL_ROOT, "moe_shared_expert_gated"),
    )
    if kdir and os.path.isdir(kdir) and kdir not in sys.path:
        sys.path.insert(0, kdir)
    try:
        from moe_shared_expert_gated import (
            fused_expert_gate_scale_add,
            fused_silu_mul_bf16,
        )
    except Exception as exc:
        logger.warning("Failed to load moe_shared_expert_gated: %s", exc)
        return None
    logger.info("Qwen4 enabled fused moe_shared_expert_gated (silu_mul + expert_gate_scale)")
    return fused_silu_mul_bf16, fused_expert_gate_scale_add


def install_moe_shared_expert_gated() -> None:
    """Patch Qwen2MoeMLP.forward to use W8A8-agnostic fused SiLU-mul + expert_gate_scale."""
    if os.environ.get("VLLM_HCU_QWEN4_FUSED_SHARED_EXPERT", "1") == "0":
        return
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP

    if getattr(Qwen2MoeMLP.forward, "_hcu_fused_shared_expert", False):
        return

    loaded = _load_moe_shared_expert()
    if loaded is None:
        return
    fused_silu_mul_bf16, fused_expert_gate_scale_add = loaded
    orig_forward = Qwen2MoeMLP.forward

    @functools.wraps(orig_forward)
    def fused_forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.expert_gate is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and getattr(self.expert_gate, "weight", None) is not None
            and self.expert_gate.weight.dtype == torch.bfloat16
            and self.expert_gate.weight.shape[0] == 1
        ):
            gate_up, _ = self.gate_up_proj(x)
            out = fused_silu_mul_bf16(gate_up)
            out, _ = self.down_proj(out)
            out = fused_expert_gate_scale_add(x, self.expert_gate.weight, out)
            return out
        return orig_forward(self, x)

    fused_forward._hcu_fused_shared_expert = True
    Qwen2MoeMLP.forward = fused_forward


@functools.lru_cache(maxsize=1)
def _load_boltops_hc_combine_norm():
    """BoltOPs `hc_combine_norm` row-split (v4) kernel, if importable.

    Enabled by default. On bs8/in32768/out64 (the only workload where the HC
    boundary is a measurable share of GPU time) a 2x2 arm experiment put both
    BOLTOPS=1 arms below both BOLTOPS=0 arms on TTFT, TPOT, median ITL,
    throughput and E2E latency: 1.0%-1.5% end to end. On bs32/in1024/out128 it
    is statistically inert (decode always falls back to Core, prefill's HC
    share is under this machine's run-to-run spread).
    """
    if not qwen4_optional_ops_enabled() or os.environ.get("VLLM_HCU_HC_COMBINE_BOLTOPS", "1") != "1":
        return None
    # New wheels export hc_combine_norm as a function, not a module.
    for name in ("boltops.generic.triton.hc_combine", "boltops.generic.triton.hc_combine_norm"):
        try:
            mod = import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name == name:
                continue
            logger.warning("Failed to load %s: %s", name, exc)
            return None
        except Exception as exc:
            logger.warning("Failed to load %s: %s", name, exc)
            return None
        if callable(vars(mod).get("_hc_combine_norm_row_split")):
            break
    else:
        logger.warning("boltops hc_combine_norm has no row-split (v4) kernel")
        return None
    logger.info(
        "Qwen4 enabled boltops hc_combine_norm v4 (row-split) for N >= %s",
        getattr(mod, "_MIN_ROW_TOKENS", 256),
    )
    return mod


_HC_NORM_FACTOR = "VLLM_HCU_HC_COMBINE_NORM_PROVIDER"


def _hc_norm_min_rows(mod):
    # On gfx936 v4 loses at 256 rows and wins from 320 rows.
    return max(
        int(getattr(mod, "_MIN_ROW_TOKENS", 256)),
        int(os.environ.get("VLLM_HCU_HC_COMBINE_BOLTOPS_MIN_ROWS", "320")),
    )


def _hc_norm_provider():
    mod = _load_boltops_hc_combine_norm()
    return "core" if mod is None else f"{mod.__name__}:{_hc_norm_min_rows(mod)}"


def _resolve_hc_norm():
    from vllm import envs

    owner = envs.environment_variables.setdefault(_HC_NORM_FACTOR, _hc_norm_provider)
    if owner is not _hc_norm_provider:
        raise RuntimeError("HC norm compile factor already has another owner")
    return _load_boltops_hc_combine_norm()


def _build_hc_combine_norm_dispatch(mod, orig):
    """Opaque op that picks boltops v4 for large rows and the Core kernel otherwise.

    The N threshold is evaluated inside the op so torch.compile sees a single
    opaque call instead of a SymInt branch in model code.
    """
    min_rows = _hc_norm_min_rows(mod)
    split_supported = getattr(mod, "_split_supported", None)
    row_split = mod._hc_combine_norm_row_split

    if not hasattr(torch.ops, "hcu_das_qwen4") or not hasattr(
        torch.ops.hcu_das_qwen4, "hc_combine_norm_v4"
    ):

        @torch.library.custom_op(
            "hcu_das_qwen4::hc_combine_norm_v4",
            mutates_args=(),
        )
        def _hc_combine_norm_v4(
            residual: torch.Tensor,
            block_output: torch.Tensor,
            injection_logits: torch.Tensor,
            norm_weight: torch.Tensor,
            eps: float,
            hc_count: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            rows, dim = residual.shape
            if (
                rows >= min_rows
                and residual.is_contiguous()
                and (
                    split_supported is None
                    or split_supported(dim // hc_count)
                )
            ):
                return row_split(
                    residual,
                    block_output,
                    injection_logits,
                    norm_weight,
                    eps,
                    hc_count,
                )
            return orig(
                residual,
                block_output,
                injection_logits,
                norm_weight,
                eps,
                hc_count,
            )

        @_hc_combine_norm_v4.register_fake
        def _hc_combine_norm_v4_fake(
            residual: torch.Tensor,
            block_output: torch.Tensor,
            injection_logits: torch.Tensor,
            norm_weight: torch.Tensor,
            eps: float,
            hc_count: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                residual.new_empty(residual.shape),
                residual.new_empty(residual.shape),
            )

    return torch.ops.hcu_das_qwen4.hc_combine_norm_v4


def install_hc_combine_norm_boltops() -> None:
    """Dispatch `hc_combine_norm` to BoltOPs v4 for prefill-sized batches.

    Core is never modified on disk: both the defining module (`ops.hc`) and the
    importing module (`hyperconnection`) are rebound here, and the Core kernel
    stays the fallback for every shape v4 does not support (decode included).
    """
    mod = _resolve_hc_norm()
    if mod is None:
        return
    import vllm.models.qwen4_exp.amd.hyperconnection as hc_conn
    import vllm.models.qwen4_exp.amd.ops.hc as hc_mod

    if getattr(hc_mod.hc_combine_norm, "_hcu_boltops_v4", False):
        return

    orig = hc_mod.hc_combine_norm
    dispatch = _build_hc_combine_norm_dispatch(mod, orig)

    @functools.wraps(orig)
    def fused_hc_combine_norm(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        hc_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return dispatch(
            residual,
            block_output,
            injection_logits,
            norm_weight,
            eps,
            hc_count,
        )

    fused_hc_combine_norm._hcu_boltops_v4 = True
    hc_mod.hc_combine_norm = fused_hc_combine_norm
    hc_conn.hc_combine_norm = fused_hc_combine_norm
    logger.info("Qwen4 patched hc_combine_norm -> boltops v4 dispatch")


# HIP graphs embed both data_ptr values. Never replace or evict a live
# allocation on growth. Geometric buckets bound retained rows to <2x the
# largest bucket, even if every intermediate request size is observed.
_GDN_NT_WS_CACHE: dict[tuple[torch.device, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_gdn_nt_workspace(
    device: torch.device, L: int, HK: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    cap_l = 1 << (max(512, L) - 1).bit_length()
    key = (device, HK, cap_l)
    cached = _GDN_NT_WS_CACHE.get(key)
    if cached is None:
        ws_q = torch.empty((cap_l, HK, 128), dtype=torch.float32, device=device)
        ws_k = torch.empty_like(ws_q)
        cached = _GDN_NT_WS_CACHE.setdefault(key, (ws_q, ws_k))
    return cached[0][:L], cached[1][:L]


def _load_gdn_conv_ssm_mtp_nt():
    if not qwen4_optional_ops_enabled() or os.environ.get("VLLM_HCU_GDN_NT_SSM", "1") == "0":
        return None
    import ctypes
    import math
    from pathlib import Path

    lib_path = Path(
        os.environ.get(
            "VLLM_HCU_GDN_NT_SSM_LIB",
            "~/.local/lib/vllm-hcu/libgdn_conv_ssm_mtp_nt_v1.so",
        )
    ).expanduser()
    if not lib_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        launch_fn = lib.gdn_conv_ssm_mtp_nt_launch
    except (OSError, AttributeError) as exc:
        logger.warning("Failed to load libgdn_conv_ssm_mtp_nt_v1.so (%s): %s", lib_path, exc)
        return None

    launch_fn.argtypes = (
        [ctypes.c_void_p] * 17
        + [ctypes.c_int] * 13
        + [ctypes.c_float] * 2
        + [ctypes.c_int64] * 10
        + [ctypes.c_void_p]
    )
    launch_fn.restype = ctypes.c_int
    replay_fn = getattr(lib, "gdn_conv_ssm_mtp_nt_launch_v2", None)
    if replay_fn is not None:
        replay_fn.argtypes = [*launch_fn.argtypes, ctypes.c_void_p, ctypes.c_void_p]
        replay_fn.restype = ctypes.c_int

    # torch.library keeps the first closure for each name. Distinguish v2
    # libraries by canonical path, stable across workers and AOT cache hits.
    op_name = "fused_gdn_conv_ssm_mtp_decode"
    if replay_fn is not None:
        from hashlib import sha256

        library_key = sha256(os.fsencode(lib_path.resolve())).hexdigest()
        op_name += f"_v2_{library_key}"
    if not hasattr(torch.ops.hcu_gdn_nt, op_name):
        @torch.library.custom_op(
            f"hcu_gdn_nt::{op_name}",
            mutates_args=("conv_state", "ssm_state", "out", "rows", "history"),
        )
        def _gdn_nt_op(
            raw_qkv: torch.Tensor,
            conv_state: torch.Tensor,
            conv_weight: torch.Tensor,
            conv_bias: torch.Tensor | None,
            a: torch.Tensor,
            b: torch.Tensor,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            state_indices: torch.Tensor,
            cu_seqlens: torch.Tensor,
            num_accepted_tokens: torch.Tensor,
            ssm_state: torch.Tensor,
            output_gate: torch.Tensor,
            norm_weight: torch.Tensor,
            out: torch.Tensor,
            max_query_len: int,
            scale: float,
            norm_eps: float,
            apply_silu: bool,
            output_gate_activation: str,
            rows: torch.Tensor | None = None,
            history: torch.Tensor | None = None,
        ) -> None:
            L = int(raw_qkv.size(0))
            num_reqs = int(state_indices.size(0))
            if L == 0 or num_reqs == 0:
                return
            HV = int(ssm_state.size(1))
            HK = (int(raw_qkv.size(1)) - HV * 128) // 256
            ws_q, ws_k = _get_gdn_nt_workspace(raw_qkv.device, L, HK)
            has_bias = 1 if (conv_bias is not None and conv_bias.numel() > 0) else 0
            bias_ptr = conv_bias.data_ptr() if has_bias else 0
            dt_bias_type = (
                0 if dt_bias.dtype == torch.float32
                else (1 if dt_bias.dtype == torch.bfloat16 else 2)
            )
            nw_is_bf16 = 1 if norm_weight.dtype == torch.bfloat16 else 0
            ssm_is_fp32 = 1 if ssm_state.dtype == torch.float32 else 0
            use_sigmoid = 1 if output_gate_activation == "sigmoid" else 0
            stream = torch.cuda.current_stream(raw_qkv.device).cuda_stream
            launch = launch_fn
            extra = ()
            if rows is not None:
                from .qwen4_gdn_replay import validate_buffers

                if replay_fn is None:
                    raise ValueError("Qwen4 GDN replay requires the HIP NT v2 ABI")
                if max_query_len != state_indices.size(1) or (
                    max_query_len == 8 and not hasattr(lib, "gdn_replay7_commit")
                ):
                    raise ValueError("incompatible GDN replay width or library")
                validate_buffers(rows, history, ssm_state, num_reqs, max_query_len)
                launch = replay_fn
                extra = (rows.data_ptr(), history.data_ptr())
            rc = launch(
                raw_qkv.data_ptr(),
                conv_state.data_ptr(),
                conv_weight.data_ptr(),
                bias_ptr,
                a.data_ptr(),
                b.data_ptr(),
                A_log.data_ptr(),
                dt_bias.data_ptr(),
                state_indices.data_ptr(),
                cu_seqlens.data_ptr(),
                num_accepted_tokens.data_ptr(),
                ssm_state.data_ptr(),
                output_gate.data_ptr(),
                norm_weight.data_ptr(),
                ws_q.data_ptr(),
                ws_k.data_ptr(),
                out.data_ptr(),
                num_reqs,
                L,
                HK,
                HV,
                int(state_indices.size(1)),
                int(conv_state.size(2)),
                int(max_query_len),
                has_bias,
                1 if apply_silu else 0,
                ssm_is_fp32,
                dt_bias_type,
                nw_is_bf16,
                use_sigmoid,
                float(scale),
                float(norm_eps),
                int(raw_qkv.stride(0)),
                int(conv_state.stride(0)),
                int(conv_state.stride(1)),
                int(conv_state.stride(2)),
                int(conv_weight.stride(0)),
                int(conv_weight.stride(1)),
                int(a.stride(0)),
                int(b.stride(0)),
                int(output_gate.stride(0)),
                int(ssm_state.stride(0)),
                stream,
                *extra,
            )
            if rc != 0:
                raise RuntimeError(f"gdn_conv_ssm_mtp_nt_launch failed with rc={rc}")

        @_gdn_nt_op.register_fake
        def _gdn_nt_fake(
            raw_qkv, conv_state, conv_weight, conv_bias, a, b, A_log, dt_bias,
            state_indices, cu_seqlens, num_accepted_tokens, ssm_state,
            output_gate, norm_weight, out, max_query_len, scale, norm_eps,
            apply_silu, output_gate_activation, rows=None, history=None,
        ) -> None:
            return None

        # Keep the commit owner with the registered launch, including when
        # another CDLL wrapper is later created for the same path.
        if replay_fn is not None:
            getattr(torch.ops.hcu_gdn_nt, op_name)._hcu_replay_lib = lib

    op = getattr(torch.ops.hcu_gdn_nt, op_name)

    def fused_gdn_conv_ssm_mtp_nt_decode(
        raw_qkv: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weight: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        ssm_state: torch.Tensor,
        output_gate: torch.Tensor,
        norm_weight: torch.Tensor,
        conv_bias: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        max_query_len: int | None = None,
        scale: float | None = None,
        norm_eps: float = 1e-6,
        apply_silu: bool = True,
        output_gate_activation: str = "sigmoid",
        replay=None,
    ) -> torch.Tensor:
        if scale is None:
            scale = 1.0 / math.sqrt(128.0)
        if max_query_len is None:
            max_query_len = int(state_indices.size(1))
        if out is None:
            out = torch.empty_like(output_gate)
        op(
            raw_qkv, conv_state, conv_weight, conv_bias, a, b, A_log, dt_bias,
            state_indices, cu_seqlens, num_accepted_tokens, ssm_state,
            output_gate, norm_weight, out, int(max_query_len), float(scale),
            float(norm_eps), bool(apply_silu), str(output_gate_activation),
            *(replay or ()),
        )
        return out

    logger.info("Qwen4 enabled pure-HIP NT float4 gdn_conv_ssm_mtp_decode (%s)", lib_path)
    fused_gdn_conv_ssm_mtp_nt_decode._hcu_nt = True
    fused_gdn_conv_ssm_mtp_nt_decode._replay_lib = (
        op._hcu_replay_lib if replay_fn is not None else None
    )
    fused_gdn_conv_ssm_mtp_nt_decode._hcu_nt_op_name = op_name
    return fused_gdn_conv_ssm_mtp_nt_decode


@functools.lru_cache(maxsize=1)
def _load_gdn_conv_ssm_mtp_decode():
    if not qwen4_optional_ops_enabled() or os.environ.get("VLLM_HCU_QWEN4_FUSED_GDN_DECODE", "1") == "0":
        return None
    nt_fn = _load_gdn_conv_ssm_mtp_nt()
    if nt_fn is not None:
        return nt_fn
    kdir = os.environ.get(
        "VLLM_HCU_GDN_CONV_SSM_DIR",
        os.path.join(_NEW_KERNEL_ROOT, "gdn_conv_ssm_mtp_decode"),
    )
    if kdir and os.path.isdir(kdir) and kdir not in sys.path:
        sys.path.insert(0, kdir)
    try:
        from gdn_conv_ssm_mtp_decode import fused_gdn_conv_ssm_mtp_decode
    except Exception as exc:
        logger.warning("Failed to load gdn_conv_ssm_mtp_decode: %s", exc)
        return None
    logger.info("Qwen4 enabled fused gdn_conv_ssm_mtp_decode (conv1d+SiLU+L2Norm+SSM+RMSNormGated)")
    return fused_gdn_conv_ssm_mtp_decode


_GDN_FACTOR = "VLLM_HCU_QWEN4_GDN_DECODE_PROVIDER"


def _explicit_triton_decode() -> bool:
    from .gdn_aiter import TRITON, requested_decode_backend

    # Core can also select Triton as its implicit ROCm fallback. Only an
    # explicit user selection vetoes the optional Qwen4 replacement.
    return (
        os.getenv("VLLM_GDN_DECODE_KERNEL", "").strip().lower() == TRITON
        or requested_decode_backend() == TRITON
    )


def _selected_gdn_decode():
    if _explicit_triton_decode():
        return None
    return _load_gdn_conv_ssm_mtp_decode()


def _gdn_provider():
    fn = _selected_gdn_decode()
    if fn is None:
        return "core"
    if getattr(fn, "_replay_lib", None) is not None:
        return fn._hcu_nt_op_name
    return "hip_nt" if getattr(fn, "_hcu_nt", False) is True else "external"


def _resolve_gdn_decode():
    from vllm import envs

    owner = envs.environment_variables.setdefault(_GDN_FACTOR, _gdn_provider)
    if owner is not _gdn_provider:
        raise RuntimeError("GDN decode compile factor already has another owner")
    return _selected_gdn_decode()


def install_gdn_conv_ssm_mtp_decode() -> None:
    """Patch QwenGatedDeltaNetAttention to use 3-stage fused HIP MTP decode.

    Routes pure speculative decode steps through `gdn_conv_ssm_mtp_decode`
    (eliminating separate causal_conv1d_update, hcu-aiter SSM, and RMSNormGated)
    while leaving prefill (hcu-ck / hcu-aiter) and mixed batches untouched.
    """
    fused_fn = _resolve_gdn_decode()
    if fused_fn is None:
        return

    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn_mod

    cls = gdn_mod.QwenGatedDeltaNetAttention
    if getattr(cls, "_hcu_fused_gdn_mtp_decode", False):
        return

    orig_init = cls.__init__
    orig_can_use = cls._can_use_fused_gdn_mtp_decode
    orig_decode_spec = cls._forward_core_decode_spec_fused_norm
    orig_core_fused_norm = cls._forward_core_fused_norm
    is_conv_state_dim_first = gdn_mod.is_conv_state_dim_first

    def _supports_layer(self) -> bool:
        norm = getattr(self, "norm", None)
        return (
            self.speculative_config is not None
            and not getattr(self, "gqa_interleaved_layout", True)
            and self.head_k_dim == 128
            and self.head_v_dim == 128
            and self.conv_kernel_size == 4
            and self.num_v_heads % self.num_k_heads == 0
            and (self.num_v_heads // self.num_k_heads) in (1, 2, 3, 4, 8)
            and self.activation in ("silu", "swish", None)
            and norm is not None
            and getattr(norm, "norm_before_gate", False)
            and getattr(norm, "bias", None) is None
            and getattr(norm, "group_size", None) is None
            and getattr(norm, "activation", None) in ("silu", "swish", "sigmoid")
        )

    @functools.wraps(orig_init)
    def patched_init(self, config, *args, **kwargs):
        orig_init(self, config, *args, **kwargs)
        # Qwen3.5 shares this Core class, including the non-interleaved layout.
        if (
            getattr(config, "model_type", None) in (
                "qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text",
            )
            and not _explicit_triton_decode()
            and _supports_layer(self)
        ):
            self.enable_fused_gdn_spec_decode = True
            self._hcu_fused_gdn_mtp_enabled = True
            if getattr(fused_fn, "_hcu_nt", False) is True and torch.cuda.is_available():
                # Match the local QKV shard used by the NT custom op.
                _get_gdn_nt_workspace(
                    torch.device("cuda", torch.cuda.current_device()),
                    512,
                    self.num_k_heads // self.tp_size,
                )
        else:
            self._hcu_fused_gdn_mtp_enabled = False

    @functools.wraps(orig_can_use)
    def patched_can_use(self, attn_metadata) -> bool:
        if getattr(self, "_hcu_fused_gdn_mtp_enabled", False):
            state_indices = attn_metadata.spec_state_indices_tensor
            cu_seqlens = attn_metadata.spec_query_start_loc
            num_accepted = attn_metadata.num_accepted_tokens
            if (
                attn_metadata.spec_sequence_masks is not None
                and attn_metadata.num_decodes == 0
                and attn_metadata.num_spec_decodes > 0
                and state_indices is not None
                and cu_seqlens is not None
                and num_accepted is not None
                and state_indices.dim() == 2
                and 1 <= state_indices.size(1) <= 8
                and self.kv_cache[1].dtype in (torch.float32, torch.bfloat16)
                and self.kv_cache[0].dtype == torch.bfloat16
            ):
                return True
        return orig_can_use(self, attn_metadata)

    @functools.wraps(orig_decode_spec)
    def patched_decode_spec(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata,
    ) -> None:
        if not getattr(self, "_hcu_fused_gdn_mtp_enabled", False):
            return orig_decode_spec(
                self,
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                output_gate=output_gate,
                core_attn_out=core_attn_out,
                attn_metadata=attn_metadata,
            )

        state_indices = attn_metadata.spec_state_indices_tensor
        cu_seqlens = attn_metadata.spec_query_start_loc
        num_accepted = attn_metadata.num_accepted_tokens
        num_requests = attn_metadata.num_spec_decodes
        num_actual_tokens = attn_metadata.num_actual_tokens

        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        sidx = state_indices[:num_requests]
        if sidx.dtype != torch.int32:
            sidx = sidx.to(torch.int32)
        if not sidx.is_contiguous():
            sidx = sidx.contiguous()
        cu = cu_seqlens[: num_requests + 1]
        if cu.dtype != torch.int32:
            cu = cu.to(torch.int32)
        if not cu.is_contiguous():
            cu = cu.contiguous()
        acc = num_accepted[:num_requests]
        if acc.dtype != torch.int32:
            acc = acc.to(torch.int32)
        if not acc.is_contiguous():
            acc = acc.contiguous()

        gate_act = self.norm.activation
        if gate_act == "swish":
            gate_act = "silu"

        decode = fused_fn
        replay_args = {}
        replay = getattr(self, "_hcu_gdn_replay", None)
        if replay is not None:
            from .qwen4_gdn_replay import MIN_BATCH

            if replay[1].size(1) == 8:
                if state_indices.size(1) != 8:
                    raise ValueError("DSpine2 requires eight logical GDN slots")
                decode = self._hcu_gdn_replay_decode
                replay_args["replay"] = replay
            elif (
                MIN_BATCH <= num_requests <= replay[0].size(0)
                and state_indices.size(1) == 4
                and attn_metadata.num_prefills == 0
                and attn_metadata.num_decodes == 0
            ):
                decode = self._hcu_gdn_replay_decode
                replay_args["replay"] = replay

        decode(
            **replay_args,
            raw_qkv=mixed_qkv[:num_actual_tokens],
            conv_state=conv_state,
            conv_weight=conv_weights,
            a=a[:num_actual_tokens],
            b=b[:num_actual_tokens],
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state_indices=sidx,
            cu_seqlens=cu,
            num_accepted_tokens=acc,
            ssm_state=self.kv_cache[1],
            output_gate=output_gate[:num_actual_tokens],
            norm_weight=self.norm.weight,
            conv_bias=self.conv1d.bias,
            out=core_attn_out[:num_actual_tokens],
            max_query_len=int(state_indices.size(1)),
            scale=float(self.head_k_dim**-0.5),
            norm_eps=float(self.layer_norm_epsilon),
            apply_silu=bool(self.activation in ("silu", "swish")),
            output_gate_activation=gate_act,
        )

    @functools.wraps(orig_core_fused_norm)
    def patched_core_fused_norm(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        if getattr(self, "_hcu_fused_gdn_mtp_enabled", False):
            from vllm.forward_context import get_forward_context

            attn_metadata_raw = get_forward_context().attn_metadata
            attn_metadata = (
                attn_metadata_raw.get(self.prefix)
                if isinstance(attn_metadata_raw, dict)
                else None
            )
            replay = getattr(self, "_hcu_gdn_replay", None)
            if (
                replay is not None
                and replay[1].size(1) == 8
                and attn_metadata is not None
                and attn_metadata.num_spec_decodes
            ):
                if not self._can_use_fused_gdn_mtp_decode(attn_metadata):
                    raise RuntimeError("Cannot fall back with compact GDN state")
                if attn_metadata.num_prefills:
                    from .qwen4_replay7 import mixed_step

                    return mixed_step(
                        self,
                        attn_metadata_raw,
                        patched_decode_spec,
                        orig_core_fused_norm,
                        (mixed_qkv, b, a, output_gate),
                        core_attn_out,
                    )
            if (
                attn_metadata is not None
                and not (
                    self._can_use_fused_gdn_mtp_decode(attn_metadata)
                    and attn_metadata.num_prefills == 0
                )
                and not mixed_qkv.is_contiguous()
            ):
                mixed_qkv = mixed_qkv.contiguous()
        return orig_core_fused_norm(
            self,
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            output_gate=output_gate,
            core_attn_out=core_attn_out,
        )

    cls.__init__ = patched_init
    cls._can_use_fused_gdn_mtp_decode = patched_can_use
    cls._forward_core_decode_spec_fused_norm = patched_decode_spec
    cls._forward_core_fused_norm = patched_core_fused_norm
    cls._hcu_fused_gdn_mtp_decode = True
    logger.info("Qwen4 patched QwenGatedDeltaNetAttention -> gdn_conv_ssm_mtp_decode")


def _hc_tp1_active() -> bool:
    # Hooks can be installed before distributed initialization. HC projections
    # are replicated, so check the live TP group inside the opaque op.
    from vllm.distributed import parallel_state

    return (
        parallel_state.model_parallel_is_initialized()
        and parallel_state.get_tensor_model_parallel_world_size() == 1
    )


def _bolt_hc_eligible(hidden, block, injection, norm, down, up, *, with_inj):
    # The Triton kernels take row strides for the block and previous injection,
    # but assume unit inner stride. Core pads the merged 256+4 projection to 272.
    rows = hidden.size(0)
    return (
        hidden.is_cuda
        and 4 <= rows <= 10240
        and _hc_tp1_active()
        and hidden.shape == (rows, 8192)
        and block.shape == (rows, 2048)
        and injection.shape == (rows, 4)
        and norm.numel() in (2048, 8192)
        and down.shape == (272 if with_inj else 256, 8192)
        and up.shape == (8192, 256)
        and block.stride(1) == injection.stride(1) == 1
        and all(t.is_contiguous() for t in (hidden, norm, down, up))
        and all(t.device == hidden.device and t.dtype == torch.bfloat16
                for t in (hidden, block, injection, norm, down, up))
    )


def _load_bolt_hc_mix():
    from importlib import import_module
    from inspect import signature

    if not qwen4_optional_ops_enabled() or not torch.cuda.is_available():
        return None
    arch = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()),
                   "gcnArchName", "").split(":")[0]
    if arch != "gfx936":
        return None
    try:
        mod = import_module("boltops.generic.triton.hc_combine")
        combine = vars(mod)["hc_combine_and_mix"]
        signature(combine).bind(*([None] * 6), eps=1e-6, use_combine=True)
    except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
        logger.warning("BoltOPs hc_combine_and_mix unavailable: %s", exc)
        return None
    # Leave the first layer's standalone mix on Core; its hidden output aliases
    # the input and has a different contract from combine_and_mix.
    return combine, None


@functools.lru_cache(maxsize=1)
def _load_hc_combine_mix_tp1():
    if not qwen4_optional_ops_enabled() or os.environ.get("VLLM_HCU_QWEN4_HC_TP1", "1") == "0":
        return None
    if os.environ.get("VLLM_HCU_QWEN4_HC_TP1") == "boltops":
        return _load_bolt_hc_mix()
    kdir = os.environ.get(
        "VLLM_HCU_HC_TP1_DIR",
        os.path.join(_NEW_KERNEL_ROOT, "hc_combine_mix_tp1"),
    )
    if kdir and os.path.isdir(kdir) and kdir not in sys.path:
        sys.path.insert(0, kdir)
    try:
        from hc_combine_mix_tp1 import hc_combine_and_mix_tp1, hc_mix_tp1
    except Exception as exc:
        logger.warning("Failed to load hc_combine_mix_tp1: %s", exc)
        return None
    logger.info("Qwen4 enabled pure-HIP hc_combine_mix_tp1 (decode T <= %s)",
                os.environ.get("VLLM_HCU_HC_TP1_MAX_ROWS", "256"))
    return hc_combine_and_mix_tp1, hc_mix_tp1


def _build_hc_tp1_ops(hc_combine_and_mix_tp1, hc_mix_tp1):
    import torch.nn.functional as F
    import vllm.models.qwen4_exp.amd.ops.hc as hc_mod

    max_rows = int(os.environ.get("VLLM_HCU_HC_TP1_MAX_ROWS", "256"))
    min_batch_rows = int(os.environ.get("VLLM_HCU_HC_TP1_MIN_BATCH_ROWS", "128"))

    def _use_hc_tp1(rows: int) -> bool:
        return (
            hc_mix_tp1 is not None
            and (rows == 1 or min_batch_rows <= rows <= max_rows)
            and _hc_tp1_active()
        )

    def _use_combine(hidden, block, injection, norm, down, up, *, with_inj):
        if hc_mix_tp1 is None:
            return _bolt_hc_eligible(hidden, block, injection, norm, down, up,
                                     with_inj=with_inj)
        return (_use_hc_tp1(hidden.size(0)) and hidden.is_cuda
                and hidden.dtype == torch.bfloat16)

    if not hasattr(torch.ops, "hcu_das_qwen4") or not hasattr(
        torch.ops.hcu_das_qwen4, "hc_combine_and_mix_with_inj"
    ):

        @torch.library.custom_op(
            "hcu_das_qwen4::hc_combine_and_mix_with_inj",
            mutates_args=(),
        )
        def _combine_and_mix_with_inj(
            hidden_states: torch.Tensor,
            prev_block_output: torch.Tensor,
            prev_injection: torch.Tensor,
            norm_weight: torch.Tensor,
            w_down_inject: torch.Tensor,
            w_up: torch.Tensor,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if _use_combine(hidden_states, prev_block_output, prev_injection,
                            norm_weight, w_down_inject, w_up, with_inj=True):
                out_h, out_blk, out_inj = hc_combine_and_mix_tp1(
                    prev_block_output,
                    hidden_states,
                    prev_injection,
                    norm_weight,
                    w_down_inject,
                    w_up,
                    eps=eps,
                    use_combine=True,
                )
                return out_h, out_blk, out_inj
            out_h, xn = hc_mod.hc_combine_norm(
                hidden_states, prev_block_output, prev_injection, norm_weight, eps, 4
            )
            down_all = F.linear(xn, w_down_inject)
            lowrank = down_all[:, :256]
            injection = down_all[:, 256:260].contiguous()
            lowrank = hc_mod.hc_silu(lowrank, 4)
            gate = F.linear(lowrank, w_up)
            out_blk = hc_mod.hc_gate_mix(xn, gate, 4)
            return out_h.contiguous(), out_blk.contiguous(), injection

        @_combine_and_mix_with_inj.register_fake
        def _combine_and_mix_with_inj_fake(
            hidden_states: torch.Tensor,
            prev_block_output: torch.Tensor,
            prev_injection: torch.Tensor,
            norm_weight: torch.Tensor,
            w_down_inject: torch.Tensor,
            w_up: torch.Tensor,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            rows = hidden_states.size(0)
            return (
                hidden_states.new_empty(hidden_states.shape),
                hidden_states.new_empty((rows, 2048)),
                hidden_states.new_empty((rows, 4)),
            )

        @torch.library.custom_op(
            "hcu_das_qwen4::hc_combine_and_mix_no_inj",
            mutates_args=(),
        )
        def _combine_and_mix_no_inj(
            hidden_states: torch.Tensor,
            prev_block_output: torch.Tensor,
            prev_injection: torch.Tensor,
            norm_weight: torch.Tensor,
            w_down: torch.Tensor,
            w_up: torch.Tensor,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if _use_combine(hidden_states, prev_block_output, prev_injection,
                            norm_weight, w_down, w_up, with_inj=False):
                out_h, out_blk, _ = hc_combine_and_mix_tp1(
                    prev_block_output,
                    hidden_states,
                    prev_injection,
                    norm_weight,
                    w_down,
                    w_up,
                    eps=eps,
                    use_combine=False,
                )
                return out_h, out_blk
            out_h, xn = hc_mod.hc_combine_norm(
                hidden_states, prev_block_output, prev_injection, norm_weight, eps, 4
            )
            lowrank = F.linear(xn, w_down)
            lowrank = hc_mod.hc_silu(lowrank, 4)
            gate = F.linear(lowrank, w_up)
            out_blk = hc_mod.hc_gate_mix(xn, gate, 4)
            return out_h.contiguous(), out_blk.contiguous()

        @_combine_and_mix_no_inj.register_fake
        def _combine_and_mix_no_inj_fake(
            hidden_states: torch.Tensor,
            prev_block_output: torch.Tensor,
            prev_injection: torch.Tensor,
            norm_weight: torch.Tensor,
            w_down: torch.Tensor,
            w_up: torch.Tensor,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            rows = hidden_states.size(0)
            return (
                hidden_states.new_empty(hidden_states.shape),
                hidden_states.new_empty((rows, 2048)),
            )

        @torch.library.custom_op(
            "hcu_das_qwen4::hc_mix_with_inj",
            mutates_args=(),
        )
        def _mix_with_inj(
            hidden_states: torch.Tensor,
            norm_weight: torch.Tensor,
            w_down_inject: torch.Tensor,
            w_up: torch.Tensor,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            rows = hidden_states.size(0)
            if _use_hc_tp1(rows) and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16:
                _, out_blk, out_inj = hc_mix_tp1(
                    hidden_states,
                    norm_weight,
                    w_down_inject,
                    w_up,
                    eps=eps,
                    use_combine=True,
                )
                return out_blk, out_inj
            xn = hc_mod.grouped_gemma_rmsnorm(hidden_states, norm_weight, eps, 4)
            down_all = F.linear(xn, w_down_inject)
            lowrank = down_all[:, :256]
            injection = down_all[:, 256:260].contiguous()
            lowrank = hc_mod.hc_silu(lowrank, 4)
            gate = F.linear(lowrank, w_up)
            out_blk = hc_mod.hc_gate_mix(xn, gate, 4)
            return out_blk.contiguous(), injection

        @_mix_with_inj.register_fake
        def _mix_with_inj_fake(
            hidden_states: torch.Tensor,
            norm_weight: torch.Tensor,
            w_down_inject: torch.Tensor,
            w_up: torch.Tensor,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            rows = hidden_states.size(0)
            return (
                hidden_states.new_empty((rows, 2048)),
                hidden_states.new_empty((rows, 4)),
            )

        @torch.library.custom_op(
            "hcu_das_qwen4::hc_mix_no_inj",
            mutates_args=(),
        )
        def _mix_no_inj(
            hidden_states: torch.Tensor,
            norm_weight: torch.Tensor,
            w_down: torch.Tensor,
            w_up: torch.Tensor,
            eps: float,
        ) -> torch.Tensor:
            rows = hidden_states.size(0)
            if _use_hc_tp1(rows) and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16:
                _, out_blk, _ = hc_mix_tp1(
                    hidden_states,
                    norm_weight,
                    w_down,
                    w_up,
                    eps=eps,
                    use_combine=False,
                )
                return out_blk
            xn = hc_mod.grouped_gemma_rmsnorm(hidden_states, norm_weight, eps, 4)
            lowrank = F.linear(xn, w_down)
            lowrank = hc_mod.hc_silu(lowrank, 4)
            gate = F.linear(lowrank, w_up)
            return hc_mod.hc_gate_mix(xn, gate, 4)

        @_mix_no_inj.register_fake
        def _mix_no_inj_fake(
            hidden_states: torch.Tensor,
            norm_weight: torch.Tensor,
            w_down: torch.Tensor,
            w_up: torch.Tensor,
            eps: float,
        ) -> torch.Tensor:
            rows = hidden_states.size(0)
            return hidden_states.new_empty((rows, 2048))

    return (
        torch.ops.hcu_das_qwen4.hc_combine_and_mix_with_inj,
        torch.ops.hcu_das_qwen4.hc_combine_and_mix_no_inj,
        torch.ops.hcu_das_qwen4.hc_mix_with_inj,
        torch.ops.hcu_das_qwen4.hc_mix_no_inj,
    )


def _bolt_hc_mix_enabled():
    loaded = _load_hc_combine_mix_tp1()
    return loaded is not None and loaded[1] is None


def install_hc_combine_mix_tp1() -> None:
    """Select a Qwen4 TP1 backend before graph capture.

    VLLM_HCU_QWEN4_HC_TP1=boltops uses BoltOPs combine_and_mix on gfx936
    for eligible BF16 batches of 4..10240 rows, leaving standalone mix on
    Core. Set 0 to disable this patch; the default retains HIP decode.
    """
    if os.environ.get("VLLM_HCU_QWEN4_HC_TP1", "1") == "0":
        return
    loaded = _load_hc_combine_mix_tp1()
    if loaded is None:
        return
    if _bolt_hc_mix_enabled():
        from vllm import envs

        # AOT must not restore these custom ops when the backend is disabled.
        owner = envs.environment_variables.setdefault(
            "VLLM_HCU_BOLTOPS_HC_MIX_ENABLED", _bolt_hc_mix_enabled
        )
        if owner is not _bolt_hc_mix_enabled:
            raise RuntimeError("BoltOPs HC mix compile factor already has another owner")
    from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual

    if getattr(GatedResidual.combine_and_mix, "_hcu_hc_tp1", False):
        return

    hc_combine_and_mix_tp1, hc_mix_tp1 = loaded
    (
        combine_and_mix_with_inj,
        combine_and_mix_no_inj,
        mix_with_inj,
        mix_no_inj,
    ) = _build_hc_tp1_ops(hc_combine_and_mix_tp1, hc_mix_tp1)

    orig_combine_and_mix = GatedResidual.combine_and_mix
    orig_mix = GatedResidual.mix

    def _eligible(self, hidden_states: torch.Tensor) -> bool:
        return (
            self.hc_count == 4
            and self.hidden_size == 2048
            and self.hc_lowrank == 256
            and hidden_states.dim() == 2
            and self.hc_norm.weight.dtype == torch.bfloat16
            and self.input_mix_weight_up.weight.dtype == torch.bfloat16
        )

    @functools.wraps(orig_combine_and_mix)
    def fused_combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ):
        if _eligible(self, hidden_states):
            if self.use_combine:
                w_down = self.input_mix_weight_down_block_inject.weight
                if w_down.dtype == torch.bfloat16:
                    return combine_and_mix_with_inj(
                        hidden_states,
                        prev_block_output,
                        prev_injection,
                        self.hc_norm.weight,
                        w_down,
                        self.input_mix_weight_up.weight,
                        float(self.config.rms_norm_eps),
                    )
            else:
                w_down = self.input_mix_weight_down.weight
                if w_down.dtype == torch.bfloat16:
                    out_h, out_blk = combine_and_mix_no_inj(
                        hidden_states,
                        prev_block_output,
                        prev_injection,
                        self.hc_norm.weight,
                        w_down,
                        self.input_mix_weight_up.weight,
                        float(self.config.rms_norm_eps),
                    )
                    return out_h, out_blk, None
        return orig_combine_and_mix(
            self, hidden_states, prev_block_output, prev_injection
        )

    @functools.wraps(orig_mix)
    def fused_mix(self, hidden_states: torch.Tensor):
        if _eligible(self, hidden_states):
            if self.use_combine:
                w_down = self.input_mix_weight_down_block_inject.weight
                if w_down.dtype == torch.bfloat16:
                    out_blk, out_inj = mix_with_inj(
                        hidden_states,
                        self.hc_norm.weight,
                        w_down,
                        self.input_mix_weight_up.weight,
                        float(self.config.rms_norm_eps),
                    )
                    return hidden_states, out_blk, out_inj
            else:
                w_down = self.input_mix_weight_down.weight
                if w_down.dtype == torch.bfloat16:
                    out_blk = mix_no_inj(
                        hidden_states,
                        self.hc_norm.weight,
                        w_down,
                        self.input_mix_weight_up.weight,
                        float(self.config.rms_norm_eps),
                    )
                    return hidden_states, out_blk, None
        return orig_mix(self, hidden_states)

    fused_combine_and_mix._hcu_hc_tp1 = True
    fused_mix._hcu_hc_tp1 = True
    GatedResidual.combine_and_mix = fused_combine_and_mix
    if hc_mix_tp1 is None:
        logger.info("Qwen4 enabled BoltOPs hc_combine_and_mix on gfx936")
        return
    GatedResidual.mix = fused_mix
    logger.info("Qwen4 patched GatedResidual -> hc_combine_mix_tp1 + boltops v4 full-range dispatch")


@functools.lru_cache(maxsize=1)
def _load_moe_router_topk():
    if os.environ.get("VLLM_HCU_QWEN4_FUSED_ROUTER_TOPK", "1") == "0":
        return None
    kdir = os.environ.get(
        "VLLM_HCU_MOE_ROUTER_TOPK_DIR",
        os.path.join(_NEW_KERNEL_ROOT, "moe_router_topk"),
    )
    if kdir and os.path.isdir(kdir) and kdir not in sys.path:
        sys.path.insert(0, kdir)
    try:
        from moe_router_topk import fused_bf16_topk_softmax
    except Exception as exc:
        logger.warning("Failed to load moe_router_topk: %s", exc)
        return None
    logger.info("Qwen4 enabled fused_bf16_topk_softmax (W8A8-decoupled Wave64 Top-8 Softmax)")
    return fused_bf16_topk_softmax


def install_moe_router_topk() -> None:
    """Patch FusedTopKRouter._compute_routing to use Wave64 direct-BF16 Top-8 Softmax.

    Covers W8A8 & BF16 Qwen4-35B-A3B (E=256, K=8, softmax) across TP1, TP1+DP2+EP2,
    and MTP Draft Model without touching the upstream router GEMM.
    """
    if os.environ.get("VLLM_HCU_QWEN4_FUSED_ROUTER_TOPK", "1") == "0":
        return
    fused_topk_fn = _load_moe_router_topk()
    if fused_topk_fn is None:
        return
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        FusedTopKRouter,
    )

    if getattr(FusedTopKRouter._compute_routing, "_hcu_fused_bf16_topk", False):
        return

    orig_compute_routing = FusedTopKRouter._compute_routing

    @functools.wraps(orig_compute_routing)
    def patched_compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ):
        if (
            self.scoring_func == "softmax"
            and self.top_k == 8
            and self.global_num_experts == 256
            and router_logits.is_cuda
            and router_logits.dim() == 2
            and router_logits.shape[1] == 256
            and router_logits.dtype == torch.bfloat16
        ):
            weights, ids = fused_topk_fn(
                router_logits,
                top_k=8,
                renormalize=self.renormalize,
            )
            if indices_type is not None and indices_type != torch.int32:
                ids = ids.to(indices_type)
            return weights, ids
        return orig_compute_routing(
            self, hidden_states, router_logits, indices_type, input_ids=input_ids
        )

    patched_compute_routing._hcu_fused_bf16_topk = True
    FusedTopKRouter._compute_routing = patched_compute_routing
    logger.info("Qwen4 patched FusedTopKRouter._compute_routing -> fused_bf16_topk_softmax")


@functools.lru_cache(maxsize=1)
def _load_qsa_output_gate():
    if os.environ.get("VLLM_HCU_QWEN4_FUSED_QSA_GATE", "1") == "0":
        return None
    import ctypes
    from pathlib import Path

    lib_path = Path(
        os.environ.get(
            "VLLM_HCU_QSA_GATE_LIB",
            "~/.local/lib/vllm-hcu/libqsa_gate_v1.so",
        )
    ).expanduser()
    try:
        fn = ctypes.CDLL(str(lib_path)).hcu_qsa_output_gate_inplace_bf16
    except (OSError, AttributeError) as exc:
        logger.warning("Failed to load qsa_gate (%s): %s", lib_path, exc)
        return None
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    logger.info("Qwen4 enabled pure-HIP qsa_output_gate_inplace (%s)", lib_path)
    return fn


def install_qsa_output_gate() -> None:
    """Patch Qwen4ExpQSAAttention.forward to use 1-launch in-place HIP bf16x8 output gating."""
    if os.environ.get("VLLM_HCU_QWEN4_FUSED_QSA_GATE", "1") == "0":
        return
    gate_fn = _load_qsa_output_gate()
    if gate_fn is None:
        return

    from importlib import import_module

    from vllm.models.qwen4_exp.amd import model as core_model
    from vllm.platforms import current_platform

    qsa_mod = import_module(core_model.Qwen4ExpQSAAttention.__module__)
    cls = qsa_mod.Qwen4ExpQSAAttention
    if getattr(cls.forward, "_hcu_fused_qsa_gate", False):
        return

    if not hasattr(torch.ops, "hcu_das_qwen4") or not hasattr(
        torch.ops.hcu_das_qwen4, "qsa_output_gate_inplace"
    ):

        @torch.library.custom_op(
            "hcu_das_qwen4::qsa_output_gate_inplace",
            mutates_args=("attn_output",),
        )
        def _qsa_output_gate_inplace(
            attn_output: torch.Tensor,
            gate: torch.Tensor,
        ) -> None:
            numel = attn_output.numel()
            if numel == 0:
                return
            if (
                attn_output.is_cuda
                and gate.is_cuda
                and attn_output.dtype == torch.bfloat16
                and gate.dtype == torch.bfloat16
                and attn_output.is_contiguous()
                and gate.is_contiguous()
                and (numel & 7) == 0
            ):
                rc = gate_fn(
                    attn_output.data_ptr(),
                    gate.data_ptr(),
                    numel,
                    torch.cuda.current_stream(attn_output.device).cuda_stream,
                )
                if rc != 0:
                    raise RuntimeError(f"hcu_qsa_output_gate_inplace_bf16 failed ({rc})")
                return
            attn_output.mul_(torch.sigmoid(gate))

        @_qsa_output_gate_inplace.register_fake
        def _qsa_output_gate_inplace_fake(
            attn_output: torch.Tensor,
            gate: torch.Tensor,
        ) -> None:
            return None

    orig_forward = cls.forward
    encode_layer_name = qsa_mod._encode_layer_name
    op_qsa_gate = torch.ops.hcu_das_qwen4.qsa_output_gate_inplace

    @functools.wraps(orig_forward)
    def fused_forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_fused_qsa_prepare:
            return orig_forward(self, positions, hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        encoded_layer_name = encode_layer_name(self.layer_name)
        attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
        gate = torch.empty_like(attn_output)
        if current_platform.opaque_attention_op():
            torch.ops.vllm.qwen4_exp_qsa_prepare_with_output(
                hidden_states,
                positions,
                qkv,
                attn_output,
                gate,
                encoded_layer_name,
            )
        else:
            qsa_mod.qwen4_exp_qsa_prepare_with_output(
                hidden_states,
                positions,
                qkv,
                attn_output,
                gate,
                encoded_layer_name,
            )
        op_qsa_gate(attn_output, gate)
        output, _ = self.o_proj(attn_output.view(num_tokens, -1))
        return output

    fused_forward._hcu_fused_qsa_gate = True
    cls.forward = fused_forward
    logger.info("Qwen4 patched Qwen4ExpQSAAttention.forward -> qsa_output_gate_inplace")


def install_mtp_share_qsa_indices() -> None:
    """Opt-in MTP Draft QSA index reuse across draft steps 1..K-1.

    When VLLM_HCU_MTP_SHARE_QSA_INDICES=1, sets `_share_mtp_indices = True` on
    LLMBaseProposer so MTP step 0 selects QSA sparse indices once and steps 1..K-1
    reuse them (`set_skip_topk(True)`), avoiding redundant Draft QSA topk scoring.
    """
    if os.environ.get("VLLM_HCU_MTP_SHARE_QSA_INDICES", "0") != "1":
        return
    from vllm.v1.spec_decode.llm_base_proposer import LLMBaseProposer

    if getattr(LLMBaseProposer.__init__, "_hcu_mtp_share_qsa_indices", False):
        return

    orig_init = LLMBaseProposer.__init__

    @functools.wraps(orig_init)
    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._share_mtp_indices = True
        logger.info("Qwen4 MTP enabled Draft QSA index reuse across draft steps (_share_mtp_indices=True)")

    patched_init._hcu_mtp_share_qsa_indices = True
    LLMBaseProposer.__init__ = patched_init
