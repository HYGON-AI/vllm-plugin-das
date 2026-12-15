# SPDX-License-Identifier: Apache-2.0
"""Manage eager PCP forward allocations on HCU."""
from __future__ import annotations

from contextlib import nullcontext
from functools import wraps
from math import prod
from time import monotonic


_SLOW_STEP_SECONDS = 2.5
_RUNTIME_HEADROOM_BYTES = 6 * 1024**3
_RUNTIME_PROFILE_MARGIN_BYTES = 1280 * 1024**2
_IDLE_RECLAIM_SECONDS = 2.0
_RUNTIME_MEMORY_CHECK_SECONDS = 1.0


def _reserve_attention_workspace(runner):
    import torch
    from vllm.v1.worker.workspace import current_workspace_manager

    # Core grows this workspace in its dummy forward. A native allocator trim
    # between persistent collectives may block a rank before its peers arrive.
    # Reserve the largest of Core's own requests before launching any layer.
    largest_bytes = 0
    largest_shapes = ()
    for attn in runner.model.modules():
        if not hasattr(attn, "_prefill_workspace_shapes"):
            continue
        rows = attn.max_num_batched_tokens
        ratio = attn.compress_ratio
        compressed = (attn.max_model_len + ratio - 1) // ratio if ratio else 0
        q = torch.empty((0, attn.head_dim), device="meta")
        shapes = attn._prefill_workspace_shapes(
            compressed + attn.window_size + rows, rows, q,
            gather=not attn._use_aiter_sparse_mla,
        )
        size = sum((prod(shape) * dtype.itemsize + 255) // 256 * 256
                   for shape, dtype in shapes)
        if size > largest_bytes:
            largest_bytes, largest_shapes = size, shapes
    if largest_shapes:
        current_workspace_manager().get_simultaneous(*largest_shapes)


def _segment_allocator_library():
    import torch
    from pathlib import Path
    from torch.utils.cpp_extension import ROCM_HOME, include_paths, library_paths
    from triton.runtime.build import compile_so_from_file

    source = Path(__file__).resolve().parents[1] / "csrc" / "hip_segment_allocator.cpp"
    return compile_so_from_file(
        str(source), "hcu_dsv41_hip_segment_allocator",
        include_dirs=include_paths("cuda"),
        library_dirs=[*library_paths("cuda"), str(Path(ROCM_HOME) / "hip/lib")],
        libraries=["c10", "c10_hip", "galaxyhip"],
        ccflags=["-std=c++17", "-D__HIP_PLATFORM_AMD__=1",
                 f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"],
    )


def _kv_budget_with_runtime_margin(worker, available_bytes):
    from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
    from ..dsa_cache_pools import IndependentDSACacheBuilder, _sizing

    config = worker.vllm_config
    builder = get_kv_cache_config_builder(config)
    if not isinstance(builder, IndependentDSACacheBuilder):
        return available_bytes
    groups = builder.get_kv_cache_groups(config, worker.get_kv_cache_spec())
    # The backing for one request already includes every physical null page.
    minimum_bytes = _sizing(config, groups).layout(1).total_bytes
    return min(available_bytes, max(minimum_bytes,
                                   available_bytes - _RUNTIME_PROFILE_MARGIN_BYTES))


def _runtime_batch_geometry(scheduler_output):
    scheduled = scheduler_output.num_scheduled_tokens
    longest = 0
    for request in scheduler_output.scheduled_new_reqs:
        if request.prompt_token_ids is not None:
            longest = max(longest, len(request.prompt_token_ids))
        elif request.prompt_embeds is not None:
            longest = max(longest, request.prompt_embeds.shape[0])
    cached = scheduler_output.scheduled_cached_reqs
    for req_id, computed in zip(cached.req_ids, cached.num_computed_tokens, strict=True):
        longest = max(longest, computed + scheduled.get(req_id, 0))
    return (int(scheduler_output.total_num_scheduled_tokens).bit_length(),
            len(scheduled).bit_length(), int(longest).bit_length())


def configure_forward_pool(context):
    cfg = context.vllm_config
    quantization = cfg.model_config.quantization
    if (quantization not in ("hcu_dsv41_ct_w4a8", "hcu_dsv41_channel_fp8")
            or cfg.kernel_config.moe_backend != "deep_gemm_mega_moe"):
        return
    import torch
    from vllm.distributed import get_pcp_group
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
    runner = context.worker.model_runner
    if getattr(runner, "_hcu_megamoe_forward_pool_enabled", False):
        return
    if torch.cuda.get_allocator_backend() != "native":
        raise RuntimeError("DSV4.1 cached HIP segments require the native PyTorch allocator")
    from ..fp4_workspace import uses_bounded_workspace

    w4a8 = quantization == "hcu_dsv41_ct_w4a8"
    pcp_size = getattr(getattr(cfg, "parallel_config", None), "prefill_context_parallel_size", 1)
    if w4a8 and pcp_size > 1:
        from ..dsv41.prefill_tokens import configure_prompt_staging
        configure_prompt_staging(runner)

    device = getattr(runner, "device", None)
    bounded = w4a8 and device is not None and uses_bounded_workspace(device)
    execute = runner.execute_model
    profile = runner.profile_run
    workspace_reserved = False

    def reserve_workspace():
        nonlocal workspace_reserved
        if not workspace_reserved:
            _reserve_attention_workspace(runner)
            workspace_reserved = True

    pool = None
    if not bounded:
        allocator = torch.cuda.memory.CUDAPluggableAllocator(
            _segment_allocator_library(), "dsv41_hip_segment_alloc", "dsv41_hip_segment_free",
        )

        def new_pool():
            return torch.cuda.MemPool(allocator.allocator(), use_on_oom=True)

        pool = new_pool()

    @wraps(execute)
    def execute_in_pool(*args, **kwargs):
        # An explicit KV budget can skip profile_run.
        reserve_workspace()
        with torch.cuda.use_mem_pool(pool):
            return execute(*args, **kwargs)

    profiling = False
    last_batch_end = None
    next_memory_check = 0.0
    released_at_pressure = {}

    @wraps(execute)
    def execute_in_native_pool(scheduler_output, *args, **kwargs):
        nonlocal last_batch_end, next_memory_check
        reserve_workspace()
        # Core takes dummy_run after intermediate_tensors; callers can pass
        # it positionally or by keyword during post-allocation warmup.
        dummy_run = args[1] if len(args) > 1 else kwargs.get("dummy_run", False)
        if profiling or scheduler_output is None or dummy_run:
            return execute(scheduler_output, *args, **kwargs)

        started = monotonic()
        idle = last_batch_end is not None and started - last_batch_end >= _IDLE_RECLAIM_SECONDS
        if idle or started >= next_memory_check:
            next_memory_check = started + _RUNTIME_MEMORY_CHECK_SECONDS
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            if free_bytes < _RUNTIME_HEADROOM_BYTES:
                geometry = _runtime_batch_geometry(scheduler_output)
                reserved_bytes = torch.cuda.memory_reserved(device)
                external_bytes = max(0, total_bytes - free_bytes - reserved_bytes)
                pressure = external_bytes // _RUNTIME_PROFILE_MARGIN_BYTES
                if pressure > released_at_pressure.get(geometry, -1):
                    # Releasing the same native segments on every poll makes
                    # the next batch allocate them back through the HIP driver.
                    # Keep reusing them until batch geometry or non-Torch
                    # workspace pressure grows, with the same startup budget.
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                    released_at_pressure[geometry] = pressure
                    logger.info("Released inactive DSV4.1 segments for batch %s at %.2f GiB free",
                                geometry, free_bytes / 1024**3)
        result = execute(scheduler_output, *args, **kwargs)
        last_batch_end = monotonic()
        elapsed = last_batch_end - started
        if log_steps and elapsed >= _SLOW_STEP_SECONDS:
            logger.warning("Slow DSV4.1 native execute_model: %.3f s", elapsed)
        return result

    log_steps = bounded and get_pcp_group().rank_in_group == 0

    @wraps(profile)
    def profile_and_release(*args, **kwargs):
        nonlocal pool, profiling
        reserve_workspace()
        speculator = getattr(runner, "speculator", None)
        tile_rows = getattr(speculator, "_hcu_context_tile_rows", 0)
        if bounded and tile_rows:
            speculator._hcu_context_tile_rows = 1024
        profiling = True
        try:
            # Core's 20 MiB profile split limit prevents reusing the free
            # hundreds-of-MiB segments dSpark needs after the target returns.
            # Keep the dummy batch size and Core's KV budget calculation.
            scope = (
                context.worker._scoped_allocator_max_split(max_split_size_mb=512)
                if bounded else nullcontext()
            )
            with scope:
                result = profile(*args, **kwargs)
        finally:
            profiling = False
            if bounded and tile_rows:
                speculator._hcu_context_tile_rows = tile_rows
        # Profile and inference have very different allocation sizes. Release
        # the dummy batch's segments before Core allocates the real KV cache.
        torch.cuda.synchronize()
        if bounded:
            # Release the dummy batch's inactive native segments before
            # the runtime forward and paged KV cache allocate real memory.
            torch.cuda.empty_cache()
        else:
            pool = new_pool()
        return result

    worker = context.worker
    if bounded and cfg.cache_config.kv_cache_memory_bytes is None:
        determine_available_memory = worker.determine_available_memory

        @wraps(determine_available_memory)
        def determine_with_runtime_margin():
            available_bytes = determine_available_memory()
            # Eager dSpark, PCP and vendor GEMM workspace can co-exist when a
            # full prefill switches shape. Core's isolated dummy does not show
            # this peak. Keep space for it before materializing the KV pools.
            budget = _kv_budget_with_runtime_margin(worker, available_bytes)
            worker.available_kv_cache_memory_bytes = budget
            if budget < available_bytes:
                logger.info_once("DSV4.1 profiling reserved %.2f GiB for runtime workspace",
                                 (available_bytes - budget) / 1024**3)
            return budget

        worker.determine_available_memory = determine_with_runtime_margin

    runner.execute_model = execute_in_native_pool if bounded else execute_in_pool
    if bounded:
        spec = getattr(cfg, "speculative_config", None)
        if (spec is not None and spec.method == "dspark" and spec.enforce_eager
                and getattr(runner, "pcp_manager", None) is not None):
            from ..dspark_graph import project_draft_context_before_pcp_gather

            project_draft_context_before_pcp_gather(runner)
    runner.profile_run = profile_and_release
    runner._hcu_megamoe_forward_pool_enabled = True
    logger.info_once("Enabled DSV4.1 MegaMoE forward memory reuse (%s)",
                     "native" if bounded else "HIP segments")
