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

import functools
from importlib import import_module
import logging
from types import ModuleType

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
            _ensure_buffer_capacity(self, deep_ep, kwargs, sms)
            logger.info(
                "HCU DeepEP HT bound Buffer.num_sms=%d "
                "(internode=%s, qps=%s, nvl_bytes=%s, rdma_bytes=%s)",
                sms,
                bool(kwargs.get("num_rdma_bytes", 0)),
                kwargs.get("num_qps_per_rank"),
                kwargs.get("num_nvl_bytes"),
                kwargs.get("num_rdma_bytes"),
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


def _resolve_num_ranks(manager: object, kwargs: dict) -> int | None:
    world_size = getattr(manager, "world_size", None)
    if isinstance(world_size, int) and world_size > 0:
        return world_size
    group = kwargs.get("group")
    if group is not None:
        try:
            import torch.distributed as dist

            size = dist.get_world_size(group)
            if isinstance(size, int) and size > 0:
                return size
        except Exception:
            return None
    return None


def _resolve_hidden_bytes(manager: object) -> int | None:
    explicit = getattr(manager, "hidden_bytes", None)
    if isinstance(explicit, int) and explicit > 0:
        return explicit
    try:
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        model_config = getattr(vllm_config, "model_config", None)
        if model_config is None:
            return None
        hidden_size = model_config.get_hidden_size()
        dtype = getattr(model_config, "dtype", None)
        itemsize = getattr(dtype, "itemsize", 2)
        if isinstance(hidden_size, int) and hidden_size > 0:
            return hidden_size * int(itemsize)
    except Exception:
        return None
    return None


# DeepEP C++ Buffer constructor enforces num_nvl_bytes / num_rdma_bytes < INT_MAX
# and alignment to NUM_BUFFER_ALIGNMENT_BYTES. Cap auto-sizing at 2046 MiB
# (2 MiB aligned, strictly below INT_MAX = 2,147,483,647).
_MAX_AUTO_BUFFER_BYTES = 2046 * 1024 * 1024


def _cap_auto_buffer_bytes(
    req_bytes: int, kind: str, sms: int, num_ranks: int, hidden_bytes: int
) -> int:
    if req_bytes > _MAX_AUTO_BUFFER_BYTES:
        logger.warning(
            "HCU DeepEP HT %s hint %d exceeds INT_MAX backend limit; clamping "
            "auto-sized buffer to %d for sms=%d, ep=%d, hidden_bytes=%d",
            kind,
            req_bytes,
            _MAX_AUTO_BUFFER_BYTES,
            sms,
            num_ranks,
            hidden_bytes,
        )
        return _MAX_AUTO_BUFFER_BYTES
    return req_bytes


def _ensure_buffer_capacity(
    manager: object, deep_ep: object, kwargs: dict, sms: int
) -> None:
    """Raise NVL/RDMA buffer bytes when higher SM count exceeds default 1 GiB."""
    buffer_cls = getattr(deep_ep, "Buffer", None)
    get_dispatch = getattr(buffer_cls, "get_dispatch_config", None)
    get_combine = getattr(buffer_cls, "get_combine_config", None)
    if not callable(get_dispatch) or not callable(get_combine):
        return
    num_ranks = _resolve_num_ranks(manager, kwargs)
    hidden_bytes = _resolve_hidden_bytes(manager)
    if num_ranks is None or hidden_bytes is None:
        return
    try:
        dispatch_cfg = get_dispatch(num_ranks)
        combine_cfg = get_combine(num_ranks)
    except Exception as exc:
        logger.debug(
            "Skipping DeepEP buffer capacity hint check for ep=%s, sms=%s: %s",
            num_ranks,
            sms,
            exc,
        )
        return
    req_nvl = max(
        int(dispatch_cfg.get_nvl_buffer_size_hint(hidden_bytes, num_ranks)),
        int(combine_cfg.get_nvl_buffer_size_hint(hidden_bytes, num_ranks)),
    )
    target_nvl = _cap_auto_buffer_bytes(
        req_nvl, "num_nvl_bytes", sms, num_ranks, hidden_bytes
    )
    cur_nvl = int(kwargs.get("num_nvl_bytes", 0))
    if target_nvl > cur_nvl:
        logger.info(
            "HCU DeepEP HT raised num_nvl_bytes %d -> %d for sms=%d, ep=%d, hidden_bytes=%d",
            cur_nvl,
            target_nvl,
            sms,
            num_ranks,
            hidden_bytes,
        )
        kwargs["num_nvl_bytes"] = target_nvl
    cur_rdma = int(kwargs.get("num_rdma_bytes", 0))
    if cur_rdma > 0:
        req_rdma = max(
            int(dispatch_cfg.get_rdma_buffer_size_hint(hidden_bytes, num_ranks)),
            int(combine_cfg.get_rdma_buffer_size_hint(hidden_bytes, num_ranks)),
        )
        target_rdma = _cap_auto_buffer_bytes(
            req_rdma, "num_rdma_bytes", sms, num_ranks, hidden_bytes
        )
        if target_rdma > cur_rdma:
            logger.info(
                "HCU DeepEP HT raised num_rdma_bytes %d -> %d for sms=%d, ep=%d, hidden_bytes=%d",
                cur_rdma,
                target_rdma,
                sms,
                num_ranks,
                hidden_bytes,
            )
            kwargs["num_rdma_bytes"] = target_rdma


def _is_missing_deep_ep(exc: ModuleNotFoundError) -> bool:
    name = getattr(exc, "name", None)
    return name == "deep_ep" or (isinstance(name, str) and name.startswith("deep_ep."))


def apply(module: ModuleType | None = None) -> bool:
    target = import_module(TARGET_MODULE) if module is None else module
    return apply_to_module(target)


def apply_ht_per_token_quant(module: ModuleType | None = None) -> bool:
    if module is None:
        try:
            target = import_module(HT_PREPARE_MODULE)
        except ModuleNotFoundError as exc:
            if _is_missing_deep_ep(exc):
                logger.debug(
                    "Optional deep_ep package is unavailable; skipping DeepEP HT per-token quant patch"
                )
                return False
            raise
    else:
        target = module
    return apply_ht_per_token_quant_to_module(target)


def apply_ht_empty_sender_fix(module: ModuleType | None = None) -> bool:
    if module is None:
        try:
            target = import_module(HT_PREPARE_MODULE)
        except ModuleNotFoundError as exc:
            if _is_missing_deep_ep(exc):
                logger.debug(
                    "Optional deep_ep package is unavailable; skipping DeepEP HT empty-sender fix"
                )
                return False
            raise
    else:
        target = module
    return apply_ht_empty_sender_fix_to_module(target)
