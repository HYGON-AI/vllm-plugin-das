# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Validate and adapt upstream scheduler interfaces consumed by HCU patches."""

from __future__ import annotations

import functools
import importlib
from types import ModuleType

from ._common import (
    load_exact_module,
    require_callable,
    require_class,
    require_signature_prefix,
)

TARGET_MODULE = "vllm.v1.core.sched.scheduler"
PATCH_ID = "platform.framework_opt.hcu_scheduler"
TARGETS = (
    f"{TARGET_MODULE}.Scheduler",
    f"{TARGET_MODULE}.Scheduler.update_draft_token_ids",
    f"{TARGET_MODULE}.Scheduler.update_draft_token_ids_in_output",
    f"{TARGET_MODULE}.Scheduler.__init__",
    f"{TARGET_MODULE}.Scheduler._update_after_schedule",
    f"{TARGET_MODULE}.Scheduler._mamba_block_aligned_split",
    f"{TARGET_MODULE}.MambaSpec",
    "vllm.v1.kv_cache_interface.iter_layer_specs",
)
_MARKER = "_vllm_hcu_scheduler_contract_validated"
_MAMBA_BLOCK_SIZE = "_vllm_hcu_mamba_block_size"


def _install_pp_spec_decode_cadence(scheduler: type) -> None:
    """Backport upstream PP speculative decode cadence fix (#52179)."""
    original = scheduler._update_after_schedule

    @functools.wraps(original)
    def _update_after_schedule(self, scheduler_output):
        original(self, scheduler_output)
        if not (
            self.use_v2_model_runner
            and self.use_pp
            and self.vllm_config.speculative_config is not None
        ):
            return

        next_step = self.current_step + self.parallel_config.pipeline_parallel_size
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if not request.is_prefill_chunk:
                request.next_decode_eligible_step = next_step

    scheduler._update_after_schedule = _update_after_schedule


def _finish_private_prompt(owner, req, proposed, original, page, local, external):
    """Avoid optional tail snapshots on a fully scheduled, private final chunk.

    The existing align allocator keeps skipped states as null blocks. A new
    chunk starts on a page boundary, so no partial source slot can be reused
    under a full-page hash. The final state is unaligned even to a hash unit
    and stays private for decode. Never skip a shared junction or checkpoint.
    """
    if (
        page != 1216 or external or not 0 < original < proposed <= 30000
        or not getattr(owner, "_hcu_private_prompt_end", False)
    ):
        return original
    cfg = owner.vllm_config
    cache = owner.cache_config
    limit = req.num_prompt_tokens
    start = req.num_computed_tokens + local
    if not (
        cache.mamba_cache_mode == "align" and cache.enable_prefix_caching
        and owner.hash_block_size == 64 and limit % 64 != 0
        and start >= page and start % page == 0 and start + proposed == limit
        and req.num_tokens == limit and req.shared_prefix_boundary <= start
        and not getattr(req, "num_preemptions", 0)
        and not getattr(req, "num_output_tokens", 0)
        and not getattr(req, "resumable", False)
        and not owner.use_eagle_block_drop
        and not owner.mamba_has_prefill_checkpoint_blocks
        and cfg.speculative_config is None and cfg.kv_transfer_config is None
        and owner.connector is None and cfg.parallel_config.tensor_parallel_size == 1
        and cfg.parallel_config.pipeline_parallel_size == 1
        and cfg.model_config.architectures == ["Qwen3_5MoeForConditionalGeneration"]
        and proposed - original <= page
        and start + original in (limit // page * page, limit // 64 * 64)
    ):
        return original
    import logging

    count = getattr(owner, "_hcu_private_hits", 0) + 1
    owner._hcu_private_hits = count
    if count in (1, 2) or count % 50 == 0:
        logging.getLogger("vllm.hcu.prompt").info(
            "Private prompt end count=%d merged=%d", count, proposed - original
        )
    return proposed


def _install_hybrid_mamba_split_block_size(
    scheduler: type, mamba_spec_type: type, iter_layer_specs
) -> None:
    """Run the official Mamba split with the actual Mamba block size.

    HCU attention keeps ``cache_config.block_size`` at the 64-token vendor
    kernel page. ``Scheduler.block_size`` is the LCM of all effective group
    sizes and can exceed the Mamba page under DCP, so retain the concrete
    ``MambaSpec.block_size`` from the official KV groups. Scope the correction
    to the upstream split and restore the kernel page immediately afterwards.
    """

    import os

    finish = os.getenv("VLLM_HCU_PRIVATE_PROMPT_END", "0") == "1"
    original_init = scheduler.__init__
    original = scheduler._mamba_block_aligned_split

    @functools.wraps(original_init)
    def __init__(
        self,
        vllm_config,
        kv_cache_config,
        structured_output_manager,
        block_size,
        *args,
        **kwargs,
    ):
        original_init(
            self,
            vllm_config,
            kv_cache_config,
            structured_output_manager,
            block_size,
            *args,
            **kwargs,
        )
        mamba_spec = next(
            (
                spec
                for group in kv_cache_config.kv_cache_groups
                for spec in iter_layer_specs(
                    getattr(group, "kv_cache_spec", None)
                )
                if isinstance(spec, mamba_spec_type)
            ),
            None,
        )
        if mamba_spec is not None:
            setattr(self, _MAMBA_BLOCK_SIZE, mamba_spec.block_size)
            if finish:
                self._hcu_private_prompt_end = True

    @functools.wraps(original)
    def _mamba_block_aligned_split(self, request, num_new_tokens, *args, **kwargs):
        cache_config = self.cache_config
        kernel_block_size = cache_config.block_size
        mamba_block_size = getattr(self, _MAMBA_BLOCK_SIZE, kernel_block_size)
        if not finish and kernel_block_size == mamba_block_size:
            return original(self, request, num_new_tokens, *args, **kwargs)
        cache_config.block_size = mamba_block_size
        try:
            stop = original(self, request, num_new_tokens, *args, **kwargs)
        finally:
            cache_config.block_size = kernel_block_size
        if not finish or len(args) > 2 or kwargs:
            return stop
        local, external = (args + (0, 0))[:2]
        return _finish_private_prompt(
            self, request, num_new_tokens, stop, mamba_block_size, local, external
        )

    scheduler.__init__ = __init__
    scheduler._mamba_block_aligned_split = _mamba_block_aligned_split


def _unfinished_prompt_tokens(scheduler):
    return sum(max(0, max(r.num_prompt_tokens,
                          getattr(r, "num_tokens", r.num_prompt_tokens) - 1)
                   - r.num_computed_tokens) for r in scheduler.running)


def _small_prompt_slots(scheduler, budget, free):
    """Estimate FCFS admission count, with no splitting or mutation of queued items."""
    from itertools import islice

    if (budget <= 0 or free < 2 or scheduler.skipped_waiting
            or getattr(getattr(scheduler, "policy", None), "value", None) != "fcfs"):
        return 1
    # Count pending prompt tails before admitting another queued prompt.
    # Leave at least one slot available to upstream for progress even if the
    # first prompt exceeds the batching budget; the token cap is unchanged.
    total = _unfinished_prompt_tokens(scheduler)
    allowed = 0
    for req in islice(scheduler.waiting, min(3, free)):
        if getattr(getattr(req, "status", None), "name", None) != "WAITING":
            break
        n = getattr(req, "num_prompt_tokens", 0)
        if n <= 0 or total + n > budget:
            break
        total += n
        allowed += 1
    return max(1, allowed)


def _install_mixed_admission(scheduler):
    """Bound new admissions while decoding without shrinking the token budget."""
    import logging
    import os

    if os.getenv("VLLM_HCU_MIXED_SINGLE_ADMIT", "0") != "1":
        return
    pack = int(os.getenv("VLLM_HCU_MIXED_PACK_BUDGET", "0"))
    pages = int(os.getenv("VLLM_HCU_MIXED_LIMIT_BLOCKS", "0"))
    if pages and not 12 <= pages <= 32:
        raise ValueError("Expected a mixed step limit of 12 to 32 blocks")
    page = 1216 if os.getenv("VLLM_HCU_QWEN_PREFIX_PAGE") == "1216" else 1088
    log = logging.getLogger("vllm.hcu.mixed_admission")
    original = scheduler.schedule

    @functools.wraps(original)
    def schedule(self, *args, **kwargs):
        cfg = self.vllm_config
        if (not getattr(self, _MAMBA_BLOCK_SIZE, None)
                or cfg.speculative_config is not None
                or cfg.parallel_config.pipeline_parallel_size != 1
                or getattr(cfg, "kv_transfer_config", None) is not None
                or self.num_waiting_for_streaming_input
                or not self.running
                or not (self.waiting or self.skipped_waiting)):
            return original(self, *args, **kwargs)
        old = self.max_num_running_reqs
        count = len(self.running)
        if count + 1 >= old or not any(
            r.num_computed_tokens >= r.num_prompt_tokens for r in self.running
        ):
            return original(self, *args, **kwargs)
        # Upstream still schedules all running sequences first. It stops new
        # admissions at this count and handles preemption and cache hits itself.
        slots = _small_prompt_slots(self, pack, old - count)
        observe = pack > 0 and (len(self.waiting) > 1 or self.skipped_waiting)
        if observe:
            from itertools import islice
            pending = _unfinished_prompt_tokens(self)
            sizes = ",".join(str(r.num_prompt_tokens) for r in islice(self.waiting, 3))
            partial = sum(r.num_computed_tokens < r.num_prompt_tokens
                          for r in self.running)
            skipped = len(self.skipped_waiting)
        # Limit the step only with active decodes and upstream chunking.
        # Leave MM boundaries, cache checkpoints and queue order to vLLM.
        limit = self.max_num_scheduled_tokens
        cap = limit
        if (pages and count >= 8 and not self.skipped_waiting
                and getattr(self.scheduler_config, "enable_chunked_prefill", False)
                and not getattr(self.scheduler_config, "disable_chunked_mm_input", False)
                and getattr(self, _MAMBA_BLOCK_SIZE) == page
                and sum(r.num_computed_tokens >= r.num_prompt_tokens
                        for r in self.running) >= 8):
            cap = min(limit, pages * page + old)
        self.max_num_scheduled_tokens = cap
        self.max_num_running_reqs = count + slots
        try:
            result = original(self, *args, **kwargs)
        finally:
            self.max_num_running_reqs = old
            self.max_num_scheduled_tokens = limit
        if cap < limit and result.total_num_scheduled_tokens >= cap - page:
            hits = getattr(self, "_hcu_mixed_limit_hits", 0) + 1
            self._hcu_mixed_limit_hits = hits
            if hits < 4 or hits % 10 == 0:
                log.info("Busy mixed limit=%d near_limit=%d actual=%d",
                         cap, hits, result.total_num_scheduled_tokens)
        n = getattr(self, "_hcu_admit_count", 0) + 1
        self._hcu_admit_count = n
        if observe:
            log.info("Prefill budget=%d head=%s partial=%d skipped=%d slots=%d new=%d tail=%d",
                     pack, sizes, partial, skipped, slots, len(result.scheduled_new_reqs),
                     pending)
        if slots > 1:
            packed = getattr(self, "_hcu_pack_count", 0) + 1
            self._hcu_pack_count = packed
            log.info("Short prompt plan=%d slots=%d admitted=%d tokens=%d",
                     packed, slots, len(result.scheduled_new_reqs),
                     result.total_num_scheduled_tokens)
        if n < 4 or n % 100 == 0:
            log.info("Mixed admission step=%d running=%d tokens=%d waiting=%d",
                     n, count, result.total_num_scheduled_tokens, len(self.waiting))
        return result

    scheduler.schedule = schedule


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    scheduler = require_class(target, "Scheduler", TARGETS[0])
    mamba_spec_type = require_class(target, "MambaSpec", TARGETS[6])
    kv_cache_interface = importlib.import_module("vllm.v1.kv_cache_interface")
    iter_layer_specs = require_callable(
        kv_cache_interface, "iter_layer_specs", TARGETS[7]
    )
    if getattr(target, _MARKER, False):
        return False

    require_signature_prefix(
        require_callable(scheduler, "update_draft_token_ids", TARGETS[1]),
        TARGETS[1],
        ("self", "draft_token_ids"),
    )
    require_signature_prefix(
        require_callable(
            scheduler,
            "update_draft_token_ids_in_output",
            TARGETS[2],
        ),
        TARGETS[2],
        ("self", "draft_token_ids", "scheduler_output"),
    )
    require_signature_prefix(
        require_callable(scheduler, "__init__", TARGETS[3]),
        TARGETS[3],
        (
            "self",
            "vllm_config",
            "kv_cache_config",
            "structured_output_manager",
            "block_size",
        ),
    )
    require_signature_prefix(
        require_callable(scheduler, "_update_after_schedule", TARGETS[4]),
        TARGETS[4],
        ("self", "scheduler_output"),
    )
    require_signature_prefix(
        require_callable(scheduler, "_mamba_block_aligned_split", TARGETS[5]),
        TARGETS[5],
        ("self", "request", "num_new_tokens"),
    )
    require_signature_prefix(
        iter_layer_specs,
        TARGETS[7],
        ("kv_cache_spec",),
    )
    _install_mixed_admission(scheduler)
    _install_pp_spec_decode_cadence(scheduler)
    _install_hybrid_mamba_split_block_size(
        scheduler, mamba_spec_type, iter_layer_specs
    )
    setattr(target, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))


__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGETS",
    "apply",
    "apply_to_module",
]
