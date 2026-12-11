# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""DeepEP HT runtime fixes for vLLM 0.33 on HCU.

1. Bind ``deep_ep.Buffer.set_num_sms()`` before creating the shared HT buffer
   when ``VLLM_HCU_DEEPEP_NUM_SMS`` is configured (upstream only calls
   ``manager.set_num_sms()`` on the DBO path, leaving plain HT at 24 SMs).
2. Honor ``quant_config.per_act_token_quant=True`` in
   ``DeepEPHTPrepareAndFinalize._receiver`` (upstream v0.33 hardcodes
   ``per_act_token_quant=False`` with a TODO, which crashes dynamic per-token
   INT8 MoE such as Qwen4Exp SlimQuant with a BF16 scalar scale error).
"""

from __future__ import annotations

import ctypes
import functools
from importlib import import_module
import logging
import os
from pathlib import Path
from types import ModuleType

import torch

from .environment import _MASTER_SWITCH, _flag, deepep_num_sms

logger = logging.getLogger(f"vllm.{__name__}")
TARGET_MODULE = "vllm.distributed.device_communicators.all2all"
HT_PREPARE_MODULE = "vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ht"
_MARKER = "_hcu_deepep_ht_sm_applied"
_WRAPPER = "_hcu_deepep_ht_sm_wrapper"
_QUANT_MARKER = "_hcu_deepep_ht_per_token_quant_applied"
_QUANT_WRAPPER = "_hcu_deepep_ht_per_token_quant_wrapper"
_EMPTY_SENDER_MARKER = "_hcu_deepep_ht_empty_sender_applied"
_EMPTY_SENDER_WRAPPER = "_hcu_deepep_ht_empty_sender_wrapper"
_OPT_LAYOUT_MARKER = "_hcu_deepep_ht_opt_layout_applied"
_OPT_LAYOUT_WRAPPER = "_hcu_deepep_ht_opt_layout_wrapper"


@functools.lru_cache(maxsize=1)
def _load_dpep_layout_v1():
    if os.environ.get("VLLM_HCU_DPEP_OPT_LAYOUT", "1") == "0":
        return None
    lib_path = Path(
        os.environ.get(
            "VLLM_HCU_DPEP_OPT_LIB",
            "~/.local/lib/dpep-opt/libdpep_opt.so",
        )
    ).expanduser()
    try:
        fn = ctypes.CDLL(str(lib_path)).dpep_layout_v1
    except (OSError, AttributeError) as exc:
        logger.warning("dpep_layout_v1 unavailable (%s); retaining stock DeepEP layout", exc)
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    logger.info("HCU DeepEP HT enabled single-pass dpep_layout_v1 (%s)", lib_path)
    return fn


class DeepEPHTSMCompatibilityError(RuntimeError):
    """Raised when vLLM's DeepEP HT seam changes unexpectedly."""


def apply_to_module(module: ModuleType) -> bool:
    if not isinstance(module, ModuleType) or module.__name__ != TARGET_MODULE:
        raise DeepEPHTSMCompatibilityError(
            f"DeepEP HT SM binding requires module {TARGET_MODULE}"
        )
    manager_cls = getattr(module, "DeepEPHTAll2AllManager", None)
    if not isinstance(manager_cls, type):
        raise DeepEPHTSMCompatibilityError(
            f"{TARGET_MODULE}.DeepEPHTAll2AllManager is unavailable"
        )
    orig_make = getattr(manager_cls, "_make_all2all_kwargs", None)
    orig_set = getattr(manager_cls, "set_num_sms", None)
    if not callable(orig_make) or not callable(orig_set):
        raise DeepEPHTSMCompatibilityError(
            f"{TARGET_MODULE}.DeepEPHTAll2AllManager methods are unavailable"
        )
    if getattr(module, _MARKER, False) and getattr(orig_make, _WRAPPER, False):
        return False

    @functools.wraps(orig_make)
    def make_all2all_kwargs(self):
        kwargs = orig_make(self)
        sms = deepep_num_sms()
        if sms is not None:
            import deep_ep  # type: ignore[import-not-found]

            self.num_sms = sms
            if kwargs.get("num_rdma_bytes", 0) > 0:
                kwargs["num_qps_per_rank"] = max(1, sms // 2)
            # Bind class-wide SM budget before deep_ep.Buffer(**kwargs) is
            # constructed so plain non-DBO HT kernels launch with grid == sms.
            deep_ep.Buffer.set_num_sms(sms)
            logger.info(
                "HCU DeepEP HT bound Buffer.num_sms=%d (internode=%s, qps=%s)",
                sms,
                bool(kwargs.get("num_rdma_bytes", 0)),
                kwargs.get("num_qps_per_rank"),
            )
        return kwargs

    @functools.wraps(orig_set)
    def set_num_sms(self, num_sms: int):
        override = deepep_num_sms()
        if override is not None:
            self.num_sms = max(getattr(self, "num_sms", override), override)
            num_sms = override
        return orig_set(self, num_sms)

    setattr(make_all2all_kwargs, _WRAPPER, True)
    setattr(set_num_sms, _WRAPPER, True)
    manager_cls._make_all2all_kwargs = make_all2all_kwargs
    manager_cls.set_num_sms = set_num_sms
    setattr(module, _MARKER, True)
    return True


def apply_ht_per_token_quant_to_module(module: ModuleType) -> bool:
    if not isinstance(module, ModuleType) or module.__name__ != HT_PREPARE_MODULE:
        raise DeepEPHTSMCompatibilityError(
            f"DeepEP HT per-token quant requires module {HT_PREPARE_MODULE}"
        )
    cls = getattr(module, "DeepEPHTPrepareAndFinalize", None)
    if not isinstance(cls, type):
        raise DeepEPHTSMCompatibilityError(
            f"{HT_PREPARE_MODULE}.DeepEPHTPrepareAndFinalize is unavailable"
        )
    orig_receiver = getattr(cls, "_receiver", None)
    if not callable(orig_receiver):
        raise DeepEPHTSMCompatibilityError(
            f"{HT_PREPARE_MODULE}.DeepEPHTPrepareAndFinalize._receiver is unavailable"
        )
    if getattr(module, _QUANT_MARKER, False) and getattr(
        orig_receiver, _QUANT_WRAPPER, False
    ):
        return False

    @functools.wraps(orig_receiver)
    def receiver(
        self,
        event,
        has_scales,
        token_data,
        expert_topk_ids,
        num_experts,
        expert_num_tokens_per_expert_list,
        expert_topk_weights,
        a1_scale,
        quant_config,
        defer_input_quant,
    ):
        if (
            _flag(_MASTER_SWITCH, default=True)
            and not quant_config.is_block_quantized
            and not defer_input_quant
            and quant_config.per_act_token_quant
        ):
            (
                expert_x,
                expert_x_scale,
                expert_tokens_meta,
                remapped_topk_ids,
                remapped_topk_weights,
            ) = orig_receiver(
                self,
                event,
                has_scales,
                token_data,
                expert_topk_ids,
                num_experts,
                expert_num_tokens_per_expert_list,
                expert_topk_weights,
                a1_scale,
                quant_config,
                True,
            )
            expert_x_scale = None
            if expert_x.numel() != 0:
                expert_x, expert_x_scale = module.moe_kernel_quantize_input(
                    expert_x,
                    a1_scale,
                    quant_dtype=quant_config.quant_dtype,
                    per_act_token_quant=True,
                    block_shape=quant_config.block_shape,
                    is_scale_swizzled=quant_config.is_scale_swizzled,
                )
            return (
                expert_x,
                expert_x_scale,
                expert_tokens_meta,
                remapped_topk_ids,
                remapped_topk_weights,
            )
        return orig_receiver(
            self,
            event,
            has_scales,
            token_data,
            expert_topk_ids,
            num_experts,
            expert_num_tokens_per_expert_list,
            expert_topk_weights,
            a1_scale,
            quant_config,
            defer_input_quant,
        )

    setattr(receiver, _QUANT_WRAPPER, True)
    cls._receiver = receiver
    setattr(module, _QUANT_MARKER, True)
    return True


def apply_ht_empty_sender_fix_to_module(module: ModuleType) -> bool:
    """Normalize empty-sender top-k tensor storage in DeepEP HT prepare_async.

    Under PCP/EP (and MTP), an empty slice/expand can keep a non-null storage
    pointer while its freshly allocated counterpart has a null pointer. DeepEP
    HT asserts that topk_ids and topk_weights agree on nullness even when this
    rank sends zero tokens (it still participates in peer combine).
    """
    if not isinstance(module, ModuleType) or module.__name__ != HT_PREPARE_MODULE:
        raise DeepEPHTSMCompatibilityError(
            f"DeepEP HT empty-sender fix requires module {HT_PREPARE_MODULE}"
        )
    cls = getattr(module, "DeepEPHTPrepareAndFinalize", None)
    if not isinstance(cls, type):
        raise DeepEPHTSMCompatibilityError(
            f"{HT_PREPARE_MODULE}.DeepEPHTPrepareAndFinalize is unavailable"
        )
    orig_prepare = getattr(cls, "prepare_async", None)
    if not callable(orig_prepare):
        raise DeepEPHTSMCompatibilityError(
            f"{HT_PREPARE_MODULE}.DeepEPHTPrepareAndFinalize.prepare_async is unavailable"
        )
    if getattr(module, _EMPTY_SENDER_MARKER, False) and getattr(
        orig_prepare, _EMPTY_SENDER_WRAPPER, False
    ):
        return False

    @functools.wraps(orig_prepare)
    def prepare_async(
        self,
        a1,
        topk_weights,
        topk_ids,
        num_experts,
        expert_map,
        apply_router_weight_on_input,
        quant_config,
        defer_input_quant=False,
    ):
        if _flag(_MASTER_SWITCH, default=True) and topk_ids.size(0) == 0:
            topk_ids = topk_ids.new_empty(topk_ids.shape)
            topk_weights = topk_weights.new_empty(topk_weights.shape)
        return orig_prepare(
            self,
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant,
        )

    setattr(prepare_async, _EMPTY_SENDER_WRAPPER, True)
    cls.prepare_async = prepare_async
    setattr(module, _EMPTY_SENDER_MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    target = import_module(TARGET_MODULE) if module is None else module
    return apply_to_module(target)


def apply_ht_per_token_quant(module: ModuleType | None = None) -> bool:
    target = import_module(HT_PREPARE_MODULE) if module is None else module
    return apply_ht_per_token_quant_to_module(target)


def apply_ht_empty_sender_fix(module: ModuleType | None = None) -> bool:
    target = import_module(HT_PREPARE_MODULE) if module is None else module
    return apply_ht_empty_sender_fix_to_module(target)


def apply_ht_opt_layout() -> bool:
    """Patch deep_ep.Buffer.get_dispatch_layout to use single-pass dpep_layout_v1
    with pre-allocated output buffers (3.13x-8.20x faster, bit-exact).
    """
    if not _flag(_MASTER_SWITCH, default=True) or os.environ.get("VLLM_HCU_DPEP_OPT_LAYOUT", "1") == "0":
        return False
    layout_fn = _load_dpep_layout_v1()
    if layout_fn is None:
        return False
    try:
        import deep_ep  # type: ignore[import-not-found]
    except ImportError:
        return False
    buf_cls = getattr(deep_ep, "Buffer", None)
    event_cls = getattr(deep_ep, "EventOverlap", None)
    if buf_cls is None or event_cls is None:
        return False
    orig_layout = getattr(buf_cls, "get_dispatch_layout", None)
    if not callable(orig_layout) or getattr(orig_layout, _OPT_LAYOUT_WRAPPER, False):
        return False

    @functools.wraps(orig_layout)
    def opt_get_dispatch_layout(
        self,
        topk_idx: torch.Tensor,
        num_experts: int,
        previous_event=None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ):
        num_ranks = int(getattr(self, "group_size", 0) or 0)
        num_rdma_bytes = int(getattr(self, "num_rdma_bytes", 0) or 0)
        num_rdma_ranks = (num_ranks // 8) if (num_rdma_bytes > 0 and num_ranks >= 8) else 0
        if (
            previous_event is None
            and not async_finish
            and not allocate_on_comm_stream
            and topk_idx.is_cuda
            and topk_idx.dtype == torch.int64
            and topk_idx.is_contiguous()
            and topk_idx.dim() == 2
            and topk_idx.size(0) > 0
            and 0 < num_ranks <= 32
            and num_experts > 0
            and num_experts % num_ranks == 0
            and (num_rdma_bytes == 0 or num_ranks >= 8)
        ):
            num_tokens, num_topk = topk_idx.shape
            device = topk_idx.device
            cache = getattr(self, "_hcu_dpep_layout_bufs", None)
            if cache is None:
                cache = {}
                self._hcu_dpep_layout_bufs = cache
            key = (device.index, num_ranks, num_experts, num_rdma_ranks)
            entry = cache.get(key)
            if entry is None or entry[3].size(0) < num_tokens:
                cap = max(4096, num_tokens)
                n_rank = torch.empty((num_ranks,), dtype=torch.int32, device=device)
                n_rdma = (
                    torch.empty((num_rdma_ranks,), dtype=torch.int32, device=device)
                    if num_rdma_ranks > 0
                    else None
                )
                n_exp = torch.empty((num_experts,), dtype=torch.int32, device=device)
                in_rank = torch.empty((cap, num_ranks), dtype=torch.bool, device=device)
                entry = (n_rank, n_rdma, n_exp, in_rank)
                cache[key] = entry
            n_rank, n_rdma, n_exp, in_rank_buf = entry
            in_rank = in_rank_buf[:num_tokens]
            rc = layout_fn(
                topk_idx.data_ptr(),
                n_rank.data_ptr(),
                n_rdma.data_ptr() if n_rdma is not None else 0,
                n_exp.data_ptr(),
                in_rank.data_ptr(),
                int(num_tokens),
                int(num_topk),
                num_ranks,
                int(num_experts),
                torch.cuda.current_stream(device).cuda_stream,
            )
            if rc != 0:
                raise RuntimeError(f"dpep_layout_v1 launch failed with rc={rc}")
            return n_rank, n_rdma, n_exp, in_rank, event_cls(None)
        return orig_layout(
            self,
            topk_idx,
            num_experts,
            previous_event=previous_event,
            async_finish=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )

    setattr(opt_get_dispatch_layout, _OPT_LAYOUT_WRAPPER, True)
    buf_cls.get_dispatch_layout = opt_get_dispatch_layout
    setattr(buf_cls, _OPT_LAYOUT_MARKER, True)
    logger.info("HCU DeepEP HT patched Buffer.get_dispatch_layout -> dpep_layout_v1")
    return True
