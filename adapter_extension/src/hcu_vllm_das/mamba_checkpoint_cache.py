# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Keep resumed Mamba states out of hashes for unrelated block boundaries on v0.33.

Process-local adapters with zero vLLM source mutation:
1. Interface: allow an internal checkpoint to reuse a private resumed Mamba slot
   once its initial state is consumed.
2. Cache manager: track mid-block resumed slots and mid-block exported checkpoints,
   excluding them from full-block hash publication and boundary offloads while
   retaining Core's exact partial-block / CoW / connector paths.
3. Scheduler: allow checkpoint-capable Mamba groups to cross a resumed physical
   block within the existing chunk budget without changing any other split rule.
"""

from __future__ import annotations

import __future__
import ast
import functools
from importlib import import_module
import inspect
import linecache
import sys
import textwrap
from types import ModuleType

INTERFACE_MODULE = "vllm.v1.kv_cache_interface"
CACHE_MODULE = "vllm.v1.core.single_type_kv_cache_manager"
SCHEDULER_MODULE = "vllm.v1.core.sched.scheduler"
CHECKPOINT_MODULE = "vllm.model_executor.layers.mamba.checkpoint"

_INTERFACE_MARKER = "_hcu_mamba_checkpoint_interface_applied"
_INTERFACE_WRAPPER = "_hcu_mamba_checkpoint_interface_wrapper"
_CACHE_MARKER = "_hcu_mamba_checkpoint_cache_applied"
_CACHE_WRAPPER = "_hcu_mamba_checkpoint_cache_wrapper"
_SCHEDULER_MARKER = "_hcu_mamba_checkpoint_scheduler_applied"
_SCHEDULER_WRAPPER = "_hcu_mamba_checkpoint_scheduler_wrapper"


class MambaCheckpointCompatibilityError(RuntimeError):
    """Raised when an audited vLLM 0.33 Mamba checkpoint seam drifts."""


def _load_exact_module(expected_name: str, module: ModuleType | None) -> ModuleType:
    target = import_module(expected_name) if module is None else module
    if not isinstance(target, ModuleType) or target.__name__ != expected_name:
        raise MambaCheckpointCompatibilityError(
            f"expected module {expected_name}, got {target!r}"
        )
    return target


def _require_class(module: ModuleType, name: str, label: str) -> type:
    cls = getattr(module, name, None)
    if not isinstance(cls, type):
        raise MambaCheckpointCompatibilityError(f"{label} is unavailable")
    return cls


def _require_callable(owner: object, name: str, label: str):
    fn = getattr(owner, name, None)
    if not callable(fn):
        raise MambaCheckpointCompatibilityError(f"{label} is unavailable")
    return fn


def _require_signature_prefix(fn, label: str, prefix: tuple[str, ...]) -> None:
    params = tuple(inspect.signature(fn).parameters)
    if params[: len(prefix)] != prefix:
        raise MambaCheckpointCompatibilityError(
            f"{label} signature changed: expected prefix {prefix}, got {params}"
        )


def is_mamba_prefill_checkpoint_valid(
    query_start: int,
    query_end: int,
    checkpoint_position: int,
    hash_block_size: int,
    mamba_block_size: int,
    checkpoint_alignment: int | None,
) -> bool:
    """Allow an internal checkpoint to reuse a private resumed Mamba slot."""
    if checkpoint_alignment is None:
        return False
    assert checkpoint_alignment > 0
    checkpoint_col = (query_end + mamba_block_size - 1) // mamba_block_size - 2
    return (
        query_start % hash_block_size == 0
        # The initial state is consumed before this private slot is exported.
        # A column before it, including -1 for a one-block query, is unsafe.
        and checkpoint_col >= query_start // mamba_block_size
        and query_start + hash_block_size <= checkpoint_position
        and query_start < checkpoint_position < query_end
        and (checkpoint_position - query_start) % checkpoint_alignment == 0
    )


def _sync_valid_predicate_consumers(replacement) -> None:
    for mod_name in (CHECKPOINT_MODULE, CACHE_MODULE, SCHEDULER_MODULE):
        loaded = sys.modules.get(mod_name)
        if loaded is not None and hasattr(loaded, "is_mamba_prefill_checkpoint_valid"):
            setattr(loaded, "is_mamba_prefill_checkpoint_valid", replacement)


def apply_interface(module: ModuleType | None = None) -> bool:
    interface = _load_exact_module(INTERFACE_MODULE, module)
    name = "is_mamba_prefill_checkpoint_valid"
    current = getattr(interface, name, None)
    if getattr(interface, _INTERFACE_MARKER, False) and getattr(
        current, _INTERFACE_WRAPPER, False
    ):
        _sync_valid_predicate_consumers(current)
        return False
    original = _require_callable(interface, name, f"{INTERFACE_MODULE}.{name}")
    _require_signature_prefix(
        original,
        f"{INTERFACE_MODULE}.{name}",
        (
            "query_start",
            "query_end",
            "checkpoint_position",
            "hash_block_size",
            "mamba_block_size",
            "checkpoint_alignment",
        ),
    )

    @functools.wraps(original)
    def replacement(*args, **kwargs):
        return is_mamba_prefill_checkpoint_valid(*args, **kwargs)

    setattr(replacement, _INTERFACE_WRAPPER, True)
    interface._hcu_original_checkpoint_valid = original
    setattr(interface, name, replacement)
    setattr(interface, _INTERFACE_MARKER, True)
    _sync_valid_predicate_consumers(replacement)
    return True


def apply_cache_manager(module: ModuleType | None = None) -> bool:
    managers = _load_exact_module(CACHE_MODULE, module)
    base = _require_class(
        managers, "SingleTypeKVCacheManager", f"{CACHE_MODULE}.SingleTypeKVCacheManager"
    )
    mamba = _require_class(managers, "MambaManager", f"{CACHE_MODULE}.MambaManager")
    names = (
        "__init__",
        "_needs_internal_checkpoint",
        "get_num_blocks_to_allocate",
        "pop_blocks_for_free",
        "cache_blocks",
    )
    wrapped = ((base, "cache_blocks"),) + tuple(
        (mamba, name) for name in names + ("_record_mid_block_states", "_refine_block_mask")
    )
    if getattr(managers, _CACHE_MARKER, False) and all(
        getattr(getattr(owner, attr, None), _CACHE_WRAPPER, False)
        for owner, attr in wrapped
    ):
        return False

    original = {
        name: _require_callable(mamba, name, f"{CACHE_MODULE}.MambaManager.{name}")
        for name in names
    }
    base_cache = _require_callable(
        base, "cache_blocks", f"{CACHE_MODULE}.SingleTypeKVCacheManager.cache_blocks"
    )
    contracts = {
        "__init__": ("self", "kv_cache_spec", "block_pool"),
        "_needs_internal_checkpoint": (
            "self",
            "request_id",
            "query_start",
            "query_end",
            "checkpoint_position",
            "prefill_end",
        ),
        "get_num_blocks_to_allocate": (
            "self",
            "request_id",
            "num_tokens",
            "new_computed_blocks",
            "total_computed_tokens",
            "num_local_computed_tokens",
            "num_tokens_main_model",
            "apply_admission_cap",
            "prefill_end",
        ),
        "pop_blocks_for_free": ("self", "request_id"),
        "cache_blocks": (
            "self",
            "request",
            "num_tokens",
            "retention_interval",
            "replay_boundaries",
        ),
    }
    for name, prefix in contracts.items():
        _require_signature_prefix(
            original[name], f"{CACHE_MODULE}.MambaManager.{name}", prefix
        )
    _require_signature_prefix(
        base_cache,
        f"{CACHE_MODULE}.SingleTypeKVCacheManager.cache_blocks",
        contracts["cache_blocks"],
    )

    @functools.wraps(original["__init__"])
    def init(self, kv_cache_spec, block_pool, **kwargs):
        original["__init__"](self, kv_cache_spec, block_pool, **kwargs)
        if self.mamba_cache_mode == "align":
            self._req_chunk_ranges = {}
            self._mid_block_states = {}

    @functools.wraps(original["_needs_internal_checkpoint"])
    def needs_checkpoint(
        self, request_id, query_start, query_end, checkpoint_position, prefill_end
    ):
        checkpoint_idx = (query_end + self.block_size - 1) // self.block_size - 2
        reuses_resumed_block = (
            query_start % self.block_size != 0
            and checkpoint_idx == query_start // self.block_size
        )
        blocks = self.req_to_blocks[request_id]
        return (
            self.has_prefill_checkpoint_blocks
            and query_end >= prefill_end
            and is_mamba_prefill_checkpoint_valid(
                query_start=query_start,
                query_end=query_end,
                checkpoint_position=checkpoint_position,
                hash_block_size=self.block_pool.hash_block_size,
                mamba_block_size=self.block_size,
                checkpoint_alignment=self.kv_cache_spec.prefill_checkpoint_alignment,
            )
            and checkpoint_idx >= 0
            and (
                reuses_resumed_block
                or checkpoint_idx >= len(blocks)
                or blocks[checkpoint_idx].is_null
                or (
                    request_id in self._allocated_block_reqs
                    and checkpoint_idx >= len(blocks) - self.num_speculative_blocks
                )
            )
        )

    @functools.wraps(original["get_num_blocks_to_allocate"])
    def get_num_blocks(
        self,
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=False,
        prefill_end=0,
    ):
        result = original["get_num_blocks_to_allocate"](
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
        )
        same_step_hit = (
            len(new_computed_blocks) > 0
            and new_computed_blocks[-1].block_hash in self.cached_blocks_this_step
        )
        if self.mamba_cache_mode == "align" and not same_step_hit:
            if not apply_admission_cap:
                self._req_chunk_ranges[request_id] = (
                    total_computed_tokens,
                    num_tokens_main_model,
                )
            # When synchronous external prefix import resumes mid-block and
            # crosses into a newer physical block in the same allocate_slots()
            # call, allocate_external_computed_blocks() reserves 1 initial-state
            # block before allocate_new_blocks() reserves the new running-state
            # block (plus any checkpoint / speculative blocks). Include that
            # external initial-state block in the admission estimate so
            # allocate_slots() never passes admission and then fails allocation.
            if (
                total_computed_tokens > num_local_computed_tokens
                and request_id not in self.num_cached_block
            ):
                skipped = (
                    self.get_num_skipped_tokens(total_computed_tokens) // self.block_size
                )
                touched = new_computed_blocks[skipped:]
                result -= self._get_num_evictable_blocks(new_computed_blocks[:skipped])
                if (
                    not touched
                    and request_id not in self._partial_hit_reqs
                    and self._has_partial_local_hit(
                        new_computed_blocks, num_local_computed_tokens
                    )
                ):
                    result -= 1
                ext_blocks = (
                    total_computed_tokens + self.block_size - 1
                ) // self.block_size
                end_blocks = (
                    num_tokens_main_model + self.block_size - 1
                ) // self.block_size
                existing = len(new_computed_blocks) + len(self.req_to_blocks[request_id])
                if existing < ext_blocks < end_blocks:
                    num_required_blocks = end_blocks + self.num_speculative_blocks
                    uncapped = num_required_blocks - existing
                    has_partial_hit = (
                        self._has_partial_local_hit(touched, num_local_computed_tokens)
                        or request_id in self._partial_hit_reqs
                    )
                    if has_partial_hit:
                        uncapped = max(uncapped, 0) + 1
                    if apply_admission_cap:
                        checkpoint_position = (
                            managers.get_mamba_prefill_checkpoint_position(
                                num_tokens_main_model,
                                self.cache_hit_alignment_tokens,
                                self.drop_eagle_checkpoint_block,
                                num_hash_lookahead_tokens=self.block_pool.num_hash_lookahead_tokens,
                            )
                        )
                        checkpoint_block = int(
                            self._needs_internal_checkpoint(
                                request_id,
                                total_computed_tokens,
                                num_tokens_main_model,
                                checkpoint_position,
                                prefill_end,
                            )
                        )
                    else:
                        checkpoint_block = int(request_id in self._checkpoints)
                    blocks_allocated = request_id in self._allocated_block_reqs
                    # When the internal checkpoint column coincides with the
                    # externally imported initial-state column (end_blocks - 2
                    # == ext_blocks - 1), both share one physical block.
                    extra_checkpoint = (
                        0
                        if checkpoint_block and (end_blocks - 2 == ext_blocks - 1)
                        else checkpoint_block
                    )
                    cap = 1 + int(has_partial_hit) + extra_checkpoint + 1
                    if not blocks_allocated:
                        cap += self.num_speculative_blocks
                    num_evictable = self._get_num_evictable_blocks(touched)
                    adjusted = min(uncapped, cap) + num_evictable
                    result = max(result, adjusted)
        return result

    @functools.wraps(original["pop_blocks_for_free"])
    def pop_blocks(self, request_id):
        result = original["pop_blocks_for_free"](self, request_id)
        if self.mamba_cache_mode == "align":
            for state in (self._req_chunk_ranges, self._mid_block_states):
                state.pop(request_id, None)
        return result

    def record_mid_block_states(self, request, query_start, query_end):
        request_id = request.request_id
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        if query_start + 1 >= prefill_end:
            self._checkpoints.pop(request_id, None)
            return
        states = self._mid_block_states.setdefault(request_id, {})
        start_idx = query_start // self.block_size
        last_idx = (query_end + self.block_size - 1) // self.block_size - 1
        if query_start % self.block_size and start_idx < last_idx:
            states[start_idx] = query_start
        checkpoint = self._checkpoints.get(request_id)
        if checkpoint is not None:
            checkpoint_position, checkpoint_idx = checkpoint
            if checkpoint_position != (checkpoint_idx + 1) * self.block_size:
                states[checkpoint_idx] = checkpoint_position
            else:
                states.pop(checkpoint_idx, None)

    def refine_block_mask(self, request, start_block, end_block, block_mask):
        states = getattr(self, "_mid_block_states", {}).get(request.request_id)
        if not states:
            return block_mask
        mask = (
            [True] * (end_block - start_block)
            if block_mask is None
            else list(block_mask)
        )
        for block_idx in states:
            if start_block <= block_idx < end_block:
                mask[block_idx - start_block] = False
        return mask

    @functools.wraps(base_cache)
    def cache_full_blocks(
        self, request, num_tokens, retention_interval=None, *, replay_boundaries
    ):
        if not isinstance(self, mamba) or not getattr(
            self, "_mid_block_states", {}
        ).get(request.request_id):
            return base_cache(
                self,
                request,
                num_tokens,
                retention_interval,
                replay_boundaries=replay_boundaries,
            )

        if not self.kv_cache_spec.prefix_cacheable:
            return
        num_cached_blocks = self.num_cached_block.get(request.request_id, 0)
        num_hashed_tokens = len(request.block_hashes) * self.block_pool.hash_block_size
        num_full_blocks = min(num_tokens, num_hashed_tokens) // self.block_size
        if num_cached_blocks >= num_full_blocks:
            return

        reachable_boundaries = [*replay_boundaries]
        if request.shared_prefix_boundary:
            reachable_boundaries.append(request.shared_prefix_boundary)
            if self.use_eagle:
                reachable_boundaries.append(
                    request.shared_prefix_boundary - self.block_size
                )

        block_mask = self.reachable_block_mask(
            start_block=num_cached_blocks,
            end_block=num_full_blocks,
            alignment_tokens=self.cache_hit_alignment_tokens,
            kv_cache_spec=self.kv_cache_spec,
            use_eagle=self.use_eagle,
            retention_interval=retention_interval,
            reachable_boundaries=reachable_boundaries,
            dcp_world_size=self.dcp_world_size,
        )
        self.block_pool.cache_full_blocks(
            request=request,
            blocks=self.req_to_blocks[request.request_id],
            num_cached_blocks=num_cached_blocks,
            num_full_blocks=num_full_blocks,
            block_size=self.block_size,
            kv_cache_group_id=self.kv_cache_group_id,
            block_mask=self._refine_block_mask(
                request, num_cached_blocks, num_full_blocks, block_mask
            ),
        )
        self.num_cached_block[request.request_id] = num_full_blocks

    @functools.wraps(original["cache_blocks"])
    def cache_blocks(
        self, request, num_tokens, retention_interval=None, *, replay_boundaries
    ):
        if self.mamba_cache_mode == "align":
            chunk_range = self._req_chunk_ranges.pop(request.request_id, None)
            if chunk_range is not None:
                self._record_mid_block_states(request, *chunk_range)
        return original["cache_blocks"](
            self,
            request,
            num_tokens,
            retention_interval,
            replay_boundaries=replay_boundaries,
        )

    replacements = {
        "__init__": init,
        "_needs_internal_checkpoint": needs_checkpoint,
        "get_num_blocks_to_allocate": get_num_blocks,
        "pop_blocks_for_free": pop_blocks,
        "cache_blocks": cache_blocks,
        "_record_mid_block_states": record_mid_block_states,
        "_refine_block_mask": refine_block_mask,
    }
    for fn in (cache_full_blocks, *replacements.values()):
        setattr(fn, _CACHE_WRAPPER, True)
    managers._hcu_original_mamba_checkpoint_methods = original
    managers._hcu_original_mamba_base_cache_blocks = base_cache
    if hasattr(managers, "is_mamba_prefill_checkpoint_valid"):
        managers.is_mamba_prefill_checkpoint_valid = is_mamba_prefill_checkpoint_valid
    base.cache_blocks = cache_full_blocks
    for name, fn in replacements.items():
        setattr(mamba, name, fn)
    setattr(managers, _CACHE_MARKER, True)
    return True


def _adapt_split(function):
    """Rewrite one audited resumed-block stop condition in memory."""
    label = f"{SCHEDULER_MODULE}.Scheduler._mamba_block_aligned_split"
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError) as exc:
        raise MambaCheckpointCompatibilityError(f"cannot inspect {label}") from exc
    if (
        function.__closure__
        or len(tree.body) != 1
        or not isinstance(tree.body[0], ast.FunctionDef)
    ):
        raise MambaCheckpointCompatibilityError(
            f"unsupported function contract for {label}"
        )
    old = ast.parse(
        "start % block_size != 0 and not use_internal_checkpoint", mode="eval"
    ).body
    new = ast.parse(
        "start % block_size != 0 and not self.mamba_has_prefill_checkpoint_blocks",
        mode="eval",
    ).body
    candidates = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.IfExp)
        and isinstance(node.body, ast.Name)
        and node.body.id == "next_block_boundary"
        and isinstance(node.orelse, ast.Constant)
        and node.orelse.value == 0
    ]
    if len(candidates) != 1:
        raise MambaCheckpointCompatibilityError(
            f"expected one resumed-block stop in {label}"
        )
    stop = candidates[0]
    if ast.dump(stop.test) == ast.dump(new):
        return function
    if ast.dump(stop.test) != ast.dump(old):
        raise MambaCheckpointCompatibilityError(f"unknown resumed-block stop in {label}")
    stop.test = new
    tree.body[0].decorator_list = []
    source = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    filename = "<hcu_vllm_das.mamba_checkpoint_scheduler>"
    namespace: dict[str, object] = {}
    exec(
        compile(
            source,
            filename,
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        ),
        function.__globals__,
        namespace,
    )
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    return functools.wraps(function)(namespace[function.__name__])


def apply_scheduler(module: ModuleType | None = None) -> bool:
    target = _load_exact_module(SCHEDULER_MODULE, module)
    scheduler = _require_class(target, "Scheduler", f"{SCHEDULER_MODULE}.Scheduler")
    name = "_mamba_block_aligned_split"
    current = getattr(scheduler, name, None)
    if getattr(target, _SCHEDULER_MARKER, False) and getattr(
        current, _SCHEDULER_WRAPPER, False
    ):
        return False
    original = _require_callable(
        scheduler, name, f"{SCHEDULER_MODULE}.Scheduler.{name}"
    )
    _require_signature_prefix(
        original,
        f"{SCHEDULER_MODULE}.Scheduler.{name}",
        (
            "self",
            "request",
            "num_new_tokens",
            "num_new_local_computed_tokens",
            "num_external_computed_tokens",
        ),
    )
    adapted = _adapt_split(original)

    @functools.wraps(original)
    def split(
        self,
        request,
        num_new_tokens,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=0,
    ):
        return adapted(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )

    setattr(split, _SCHEDULER_WRAPPER, True)
    target.is_mamba_prefill_checkpoint_valid = is_mamba_prefill_checkpoint_valid
    target._hcu_original_checkpoint_split = original
    setattr(scheduler, name, split)
    setattr(target, _SCHEDULER_MARKER, True)
    return True


def apply_all() -> tuple[bool, bool, bool]:
    """Install interface, cache-manager, and scheduler adapters in order."""
    return (apply_interface(), apply_cache_manager(), apply_scheduler())
