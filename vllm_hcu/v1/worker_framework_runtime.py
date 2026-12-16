# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU-owned helpers for worker framework adapters."""

from __future__ import annotations

import functools
import importlib
import inspect
from contextlib import contextmanager


_SPLIT_GROUP_COMPAT_MARKER = "_vllm_hcu_backend_compat"
_PA_GRAPH_PREPARE_MARKER = "_vllm_hcu_pa_graph_preparation"


def _qwen_pa_decode_model_supported(config: object) -> bool:
    """Reject metadata-ineligible models before loading or reserving PA state."""
    try:
        model, parallel, cache = (
            config.model_config, config.parallel_config, config.cache_config
        )
        return (
            hasattr(cache, "kv_cache_memory_bytes")
            and str(model.dtype) == "torch.bfloat16"
            and model.get_head_size() == 256
            and model.get_num_attention_heads(parallel) == 16
            and model.get_num_kv_heads(parallel) == 2
            and cache.cache_dtype == "fp8_e5m2"
        )
    except (AttributeError, TypeError, ValueError):
        return False


def install_qwen_pa_decode_graph_preparation() -> bool:
    """Prepare the actual MRV2 capture stream outside CUDA graph capture.

    MRV2 enters this module-local distributed context before its warmup and
    explicitly passes that current stream to ``torch.cuda.graph``. Do not
    replace the distributed context, stream, graph pool or Core implementation.
    """
    pa = importlib.import_module("vllm_hcu.ops.qwen_pa_decode")
    if not pa.enabled():
        return False
    module = importlib.import_module("vllm.v1.worker.gpu.cudagraph_utils")
    original = module.graph_capture
    if getattr(original, _PA_GRAPH_PREPARE_MARKER, False):
        return False

    @contextmanager
    @functools.wraps(original)
    def graph_capture_with_pa(device):
        with original(device=device) as capture_context:
            if pa.graph_preparation_allowed(device):
                pa.prepare_for_stream(device)
            yield capture_context

    setattr(graph_capture_with_pa, _PA_GRAPH_PREPARE_MARKER, True)
    module.graph_capture = graph_capture_with_pa
    return True


def configure_qwen_pa_decode_worker(worker: object) -> None:
    """Qualify after device binding; deny unproved concurrent graph ownership."""
    pa = importlib.import_module("vllm_hcu.ops.qwen_pa_decode")
    if not pa.enabled():
        return
    config = worker.vllm_config
    parallel = config.parallel_config
    allow_graphs = (
        worker.use_v2_model_runner
        and _qwen_pa_decode_model_supported(config)
        # Core treats this value as an explicit KV budget, not free device
        # memory. Keep that budget intact and retain native attention instead
        # of allocating an additional unbudgeted capture workspace.
        and config.cache_config.kv_cache_memory_bytes is None
        and not parallel.enable_dbo
        and config.speculative_config is None
        and parallel.tensor_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and parallel.data_parallel_size == 1
    )
    # Core also permanently denies a second worker owner on the same device.
    pa.configure_worker(worker.device, allow_graphs=allow_graphs)
    if allow_graphs and pa.prepare_for_device(worker.device):
        install_qwen_pa_decode_graph_preparation()


def prepare_qwen_pa_decode_profile(model_runner: object) -> bool:
    """Allocate the eager compute workspace inside Worker.memory_profiling."""
    pa = importlib.import_module("vllm_hcu.ops.qwen_pa_decode")
    if not pa.enabled() or not pa.prepare_for_device(model_runner.device):
        return False
    import torch

    # main_stream is Core MRV2's cached execution stream, not an output-copy
    # stream. Keep this permanent allocation in the existing profile peak.
    with torch.cuda.device(model_runner.device), torch.cuda.stream(
        model_runner.main_stream
    ):
        return pa.prepare_for_stream(model_runner.device)


def profile_qwen_pa_decode_graph_memory(model_runner: object, profile) -> int:
    """Drop temporary PA buffers only after Core destroys its profiling graphs."""
    model_runner._hcu_pa_profile_workspace_bytes = 0
    pa = importlib.import_module("vllm_hcu.ops.qwen_pa_decode")
    if not pa.graph_preparation_allowed(model_runner.device):
        return profile()
    keep = pa.snapshot_prepared_streams(model_runner.device)
    # On failure leave buffers alive: Core teardown may itself have failed.
    # A successful return proves its clear_all_graphs/_teardown finally ran.
    measured = profile()
    created = pa.snapshot_prepared_streams(model_runner.device) - keep
    if created:
        workspace_bytes = len(created) * pa.workspace_size_bytes()
        # Core includes the preparation once before its per-graph samples.
        # Credit only bytes actually represented by the returned estimate.
        model_runner._hcu_pa_profile_workspace_bytes = min(
            workspace_bytes, max(int(measured), 0)
        )
        # This API synchronizes before releasing only the temporary streams.
        pa.release_profile_workspaces(model_runner.device, keep)
    return measured


def reserve_qwen_pa_decode_graph_memory(worker: object, available: int) -> int:
    """Reserve one real serial capture buffer if Core did not already budget it."""
    config = worker.vllm_config
    if (not _qwen_pa_decode_model_supported(config)
            or config.cache_config.kv_cache_memory_bytes is not None):
        return available
    pa = importlib.import_module("vllm_hcu.ops.qwen_pa_decode")
    if not pa.graph_preparation_allowed(worker.device):
        return available
    if (
        config.model_config.enforce_eager
        or config.compilation_config.cudagraph_mode.name == "NONE"
        or not pa.prepare_for_device(worker.device)
    ):
        return available
    # The admitted MRV2 path has one target manager, no DBO/speculator, and
    # one graph_capture context per real capture_model(). Its new stream owns
    # a separate buffer from the permanent eager compute workspace.
    reserve = pa.workspace_size_bytes()
    envs = importlib.import_module("vllm.envs")
    if (
        envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
        and getattr(worker, "cudagraph_memory_estimate", 0) > 0
    ):
        reserve -= min(
            reserve,
            getattr(worker.model_runner, "_hcu_pa_profile_workspace_bytes", 0),
        )
    if reserve:
        available -= reserve
        if available <= 0:
            raise RuntimeError("PA512 capture workspace leaves no KV cache budget")
        if hasattr(worker, "available_kv_cache_memory_bytes"):
            worker.available_kv_cache_memory_bytes = available
        importlib.import_module("vllm.logger").init_logger("vllm." + __name__).info(
            "Reserved %d bytes for the PA512 capture-stream workspace; "
            "KV cache budget is %d bytes", reserve, available
        )
    return available


def install_split_group_backend_compat(distributed: object) -> bool:
    """Adapt vLLM's split_group call to Torch versions without ``backend``.

    Torch 2.11 removed the keyword while vLLM 0.25.1 still supplies it.  The
    vLLM split-group path creates a device-bound parent process group with
    both Gloo and NCCL backends, so children can inherit those backends when
    the obsolete selector is omitted.
    """

    split_group = getattr(distributed, "split_group")
    if getattr(split_group, _SPLIT_GROUP_COMPAT_MARKER, False):
        return False
    try:
        parameters = inspect.signature(split_group).parameters
    except (TypeError, ValueError):
        return False
    if "backend" in parameters:
        return False

    @functools.wraps(split_group)
    def split_group_compat(*args, backend=None, **kwargs):
        del backend
        return split_group(*args, **kwargs)

    setattr(split_group_compat, _SPLIT_GROUP_COMPAT_MARKER, True)
    setattr(distributed, "split_group", split_group_compat)
    return True


@contextmanager
def suppress_pp_v2_warmup_sample_broadcast(model_runner: object):
    """Skip synthetic sampled-token broadcasts during PP+spec warmup.

    MRV2 warmup drives each PP rank with synthetic scheduler state.  With
    speculative decoding, that state can make a non-last rank enqueue a
    sampled-token receive when the last rank skips the matching broadcast.
    The unmatched side-stream collective survives warmup and stalls the first
    real request.  No rank consumes warmup samples, so suppress both sides and
    retain the terminal device sync as a check that all real work completed.
    """

    pp_handler = getattr(model_runner, "pp_handler")
    receive = getattr(pp_handler, "receive")
    broadcast = getattr(pp_handler, "broadcast")
    broadcast_drafts = getattr(pp_handler, "broadcast_drafts", None)
    suppress_attr = "_vllm_hcu_suppress_pp_spec_draft_sync"
    missing = object()
    previous_suppress = getattr(model_runner, suppress_attr, missing)
    setattr(model_runner, suppress_attr, True)
    setattr(pp_handler, "receive", lambda *args, **kwargs: False)
    setattr(pp_handler, "broadcast", lambda *args, **kwargs: None)
    if broadcast_drafts is not None:
        setattr(pp_handler, "broadcast_drafts", lambda *args, **kwargs: None)
    try:
        yield
    finally:
        setattr(pp_handler, "receive", receive)
        setattr(pp_handler, "broadcast", broadcast)
        if broadcast_drafts is not None:
            setattr(pp_handler, "broadcast_drafts", broadcast_drafts)
        if previous_suppress is missing:
            delattr(model_runner, suppress_attr)
        else:
            setattr(model_runner, suppress_attr, previous_suppress)


def share_eagle_topk_buffer(target_model: object, eagle_model: object) -> object:
    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_inner = getattr(target_language_model, "model", None)
    draft_inner = getattr(eagle_model, "model", None)
    if (
        target_inner is None
        or draft_inner is None
        or not hasattr(target_inner, "topk_indices_buffer")
    ):
        return eagle_model
    target_buffer = target_inner.topk_indices_buffer
    if target_buffer is None:
        return eagle_model
    for _, child in draft_inner.named_modules():
        if hasattr(child, "topk_indices_buffer"):
            child.topk_indices_buffer = target_buffer
    return eagle_model


def deep_gemm_has_sms_api(module: object) -> bool:
    if not module.has_deep_gemm():
        return False
    try:
        deep_gemm = importlib.import_module("deep_gemm")
    except (ImportError, RuntimeError):
        return False
    return callable(getattr(deep_gemm, "set_num_sms", None)) and callable(
        getattr(deep_gemm, "get_num_sms", None)
    )


def create_sm_control_context_without_compute(module: object, parallel_config: object):
    comm_sms = int(module.envs.VLLM_DBO_COMM_SMS)
    set_comm_sms = lambda sms: None
    if parallel_config.enable_expert_parallel:
        ep_group = module.get_ep_group()
        device_communicator = ep_group.device_communicator
        all2all_manager = (
            None
            if device_communicator is None
            else device_communicator.all2all_manager
        )
        if all2all_manager is not None:
            max_sms_used = all2all_manager.max_sms_used()
            if max_sms_used is not None:
                comm_sms = min(comm_sms, max_sms_used)
        if comm_sms > 0 and all2all_manager is not None:
            set_comm_sms = lambda sms: all2all_manager.set_num_sms(sms)
    return module.SMControlContextManager(
        comm_sms=comm_sms,
        set_comm_sms=set_comm_sms,
        set_compute_sms=lambda sms: None,
    )


def maybe_create_ubatch_slices(
    module: object,
    should_ubatch: bool,
    num_scheduled_tokens: object,
    num_tokens_padded: int,
    num_reqs_padded: int,
    num_ubatches: int,
    split_point: list[int] | int | None = None,
):
    if not should_ubatch:
        return None, None
    num_tokens_padded = int(num_tokens_padded)
    num_reqs_padded = int(num_reqs_padded)
    num_ubatches = int(num_ubatches)
    if num_ubatches <= 0:
        raise ValueError("num_ubatches must be positive")
    if split_point is None:
        split_point = num_tokens_padded // num_ubatches
    if isinstance(split_point, list):
        token_split_points = [int(point) for point in split_point]
        if len(token_split_points) != num_ubatches - 1:
            raise ValueError("split_point list must contain num_ubatches - 1 entries")
    else:
        split = int(split_point)
        token_split_points = [split * index for index in range(1, num_ubatches)]
    if token_split_points != sorted(token_split_points):
        raise ValueError("ubatch split points must be monotonically increasing")
    if any(point < 0 or point > num_tokens_padded for point in token_split_points):
        raise ValueError("ubatch split points must be within the padded token range")

    cu_num_tokens = module.np.zeros(
        len(num_scheduled_tokens) + 1, dtype=module.np.int32
    )
    module.np.cumsum(
        num_scheduled_tokens, dtype=module.np.int32, out=cu_num_tokens[1:]
    )
    ubatch_slices = []
    start_token = 0
    for end_token in token_split_points + [int(cu_num_tokens[-1])]:
        end_token = int(end_token)
        token_slice = slice(start_token, end_token)
        req_start = int(
            module.np.searchsorted(cu_num_tokens, start_token, side="right") - 1
        )
        req_stop = int(
            module.np.searchsorted(cu_num_tokens, end_token, side="left")
        )
        ubatch_slices.append(
            module.UBatchSlice(slice(req_start, req_stop), token_slice)
        )
        start_token = end_token

    padded = module._pad_out_ubatch_slices(
        ubatch_slices, num_tokens_padded, num_reqs_padded
    )
    assert sum(item.num_tokens for item in padded) == num_tokens_padded
    return ubatch_slices, padded


__all__ = [
    "configure_qwen_pa_decode_worker",
    "create_sm_control_context_without_compute",
    "deep_gemm_has_sms_api",
    "install_split_group_backend_compat",
    "install_qwen_pa_decode_graph_preparation",
    "maybe_create_ubatch_slices",
    "prepare_qwen_pa_decode_profile",
    "profile_qwen_pa_decode_graph_memory",
    "reserve_qwen_pa_decode_graph_memory",
    "share_eagle_topk_buffer",
    "suppress_pp_v2_warmup_sample_broadcast",
]
