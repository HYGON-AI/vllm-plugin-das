# SPDX-License-Identifier: Apache-2.0
"""Opt-in V4 Flash DSpark model entries for standalone DP8 decode."""
import asyncio
import os
from copy import copy
from functools import wraps

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from . import dsv4_prefill
from .dsv4_prefill import ARCH, _key, _registry, is_flash

ENTRY = "das_hcu_dsv4_decode"
CAPABILITY = "dsv4-decode"
_MODULE = "hcu_vllm_das.models.dsv4_decode"
_MODELS = {
    ARCH: (ARCH, "HcuV4DecodeForCausalLM"),
    "DSparkDraftModel": ("DSparkDeepseekV4ForCausalLM", "HcuV4DraftForCausalLM"),
}
_entries = {}
_dp_route = None
_dp_add = None
_IDLE_PREFILL = "_hcu_dsv4_idle_prefill"


def _idle_rank_depth(engine, count, shortest, longest):
    """Only accelerate an idle wave that can finish prefill in lockstep."""
    if not count or engine.engine_core.reqs_in_flight:
        return 0
    cfg = engine.vllm_config
    if not use_auto(cfg) or cfg.kv_transfer_config is not None:
        return 0
    sched = cfg.scheduler_config
    if (sched.scheduler_cls != "hcu_vllm_das.dsv4_scheduler.DSV4DecodeScheduler"
            or not sched.long_prefill_token_threshold_adaptive):
        return 0
    ranks = len(engine.engine_core.core_engines)
    # Uneven rank depths or dissimilar prompt lengths can leave one rank
    # running HT after a peer has started decoding. Keep small chunks there.
    if count > ranks and count % ranks:
        return 0
    depth = max(1, count // ranks)
    if depth > sched.max_num_seqs:
        return 0
    share = sched.max_num_batched_tokens // depth
    if (shortest <= 2 * sched.long_prefill_token_threshold or share <= 0
            or (shortest - 1) // share != (longest - 1) // share):
        return 0
    return depth


class _IdleBurst:
    """Coalesce registered arrivals before dispatch with one bounded timer per burst.

    With only a few established decoders, admitting a whole DP wave of long
    prompts at once monopolizes every EP rank. Let those decoders finish if
    they can do so within the queueing budget. Later arrivals cannot reset
    the deadline. Don't hold ordinary, small or priority requests for a drain.
    """

    def __init__(self, engine, residents=(), grace=0.0):
        self.engine = engine
        self.ready = asyncio.Event()
        self.count = self.tokens = 0
        self.shortest = self.longest = 0
        self.rank_depth = 0
        self.residents = frozenset(residents)
        loop = asyncio.get_running_loop()
        start = loop.time()
        self.last_arrival = start
        self.deadline = start + 0.060
        self.idle_limit = start + 0.600
        self.drain_deadline = start + grace
        if self.residents:
            loop.call_at(min(self.deadline, self.drain_deadline), self._release)
        else:
            loop.call_later(0.012, self._check)

    def _check(self):
        # Rendering can deliver the first one or two long requests well
        # before their peers. Don't start a large HT step on that partial
        # wave and leave the other ranks to trickle through LL during decode.
        loop = asyncio.get_running_loop()
        if self.count and self.longest > 1024:
            # Tokenization of long prompts can span multiple renderer
            # batches. Scale the quiet period with prompt size, with a
            # hard deadline from the first arrival even under steady load.
            windows = min(5, (self.longest + 8191) // 8192)
            deadline = min(self.idle_limit, self.last_arrival + windows * 0.060)
            if loop.time() < deadline:
                loop.call_at(deadline, self._check)
                return
        elif self.count > 2:
            loop.call_at(self.deadline, self._release)
            return
        self._release()

    def _release(self):
        if self.residents and self.count >= 8 and self.tokens >= 8 * 8192 * 2:
            loop = asyncio.get_running_loop()
            remaining = self.drain_deadline - loop.time()
            active = self.engine.engine_core.reqs_in_flight
            if remaining > 0 and not self.residents.isdisjoint(active):
                loop.call_later(min(remaining, 0.020), self._release)
                return
        # Snapshot once before any waiter can charge its rank.
        self.rank_depth = _idle_rank_depth(
            self.engine, self.count, self.shortest, self.longest)
        self.engine._dsv4_idle_burst = None
        self.ready.set()

    async def wait(self, tokens, queue):
        # Keeping the bounds of a cancelled request can only disable the fast path.
        self.shortest = min(self.shortest, tokens) if self.count else tokens
        self.longest = max(self.longest, tokens) if self.count else tokens
        self.last_arrival = asyncio.get_running_loop().time()
        self.count += 1
        self.tokens += tokens
        # Abort produces a terminal output. Wake the caller immediately,
        # leaving that output in the collector for generate() to consume.
        released = asyncio.create_task(self.ready.wait())
        aborted = asyncio.create_task(queue.ready.wait())
        try:
            await asyncio.wait((released, aborted), return_when=asyncio.FIRST_COMPLETED)
        finally:
            released.cancel()
            aborted.cancel()
            self.tokens -= tokens
            self.count -= 1


def _decode_grace_ms(cfg):
    extra = getattr(cfg, "additional_config", None)
    if not isinstance(extra, dict):
        return 0
    grace = extra.get("dsv4_decode_grace_ms", 0)
    if type(grace) is not int or not 0 <= grace <= 10000:
        raise ValueError("Expected dsv4_decode_grace_ms between 0 and 10000")
    return grace


def _new_burst(engine, tokens):
    active = engine.engine_core.reqs_in_flight
    if not active:
        return _IdleBurst(engine)
    if len(active) > 8 or tokens <= 8192:
        return None

    # Only a single frontend can account for every live request. Do not
    # split a burst already in prefill, or wait on streaming-input sessions.
    states = engine.output_processor.request_states
    for key in active:
        state = states.get(key)
        if state is None or state.is_prefilling or state.streaming_input:
            return None
        if state.max_tokens_param is None or state.detokenizer is None:
            return None
        if state.max_tokens_param - state.detokenizer.num_output_tokens() > 1024:
            return None
    grace = _decode_grace_ms(engine.vllm_config)
    return _IdleBurst(engine, active, grace / 1000) if grace else None


def _local_kv(cfg):
    # The built-in decode benchmark fills blocks synchronously on this
    # worker. Real transfers and external connector implementations stay out.
    transfer = cfg.kv_transfer_config
    local_fill = (getattr(transfer, "kv_connector", None) == "DecodeBenchConnector"
                  and getattr(transfer, "kv_connector_module_path", None) is None)
    return transfer is None or local_fill


def _supports_local_dp(client):
    cfg = getattr(client, "vllm_config", None)
    if (getattr(client, "client_count", None) != 1
            or not hasattr(client, "reqs_in_flight") or len(client.core_engines) != 8
            or not is_flash(cfg) or not _local_kv(cfg)):
        return False
    try:
        validate(cfg, frontend=True)
    except ValueError:
        return False
    return True


async def _rollback_dispatch(client, rid, *, already_aborted):
    from vllm.v1.engine.async_llm import logger

    # Routing charges the rank before the transport can fail. A concurrent
    # abort may already have sent ABORT and removed the frontend state.
    if rid not in client.reqs_in_flight:
        return
    try:
        if not already_aborted:
            await client.abort_requests_async([rid])
    except Exception:
        logger.warning("Failed to abort after dispatch error", exc_info=True)
    finally:
        # A finished notification may have released the rank during abort.
        rank = client.reqs_in_flight.pop(rid, None)
        if rank is not None:
            client.engine_inflight[rank] -= 1


def _align_idle_burst(add):
    """Delay only the EngineCore send, keeping AsyncLLM admission and abort visible."""
    from vllm.v1.engine.async_llm import logger

    @wraps(add)
    async def enqueue(engine, request, prompt, parent_req, index, queue):
        client = engine.engine_core
        if (not _supports_local_dp(client) or parent_req is not None
                or request.resumable or request.data_parallel_rank is not None
                or not request.prompt_token_ids or request.priority
                or request.request_id in client.reqs_in_flight
                or engine.output_processor.has_request(request.request_id)):
            return await add(engine, request, prompt, parent_req, index, queue)

        tokens = len(request.prompt_token_ids)
        burst = getattr(engine, "_dsv4_idle_burst", None)
        if burst is None:
            burst = _new_burst(engine, tokens)
            engine._dsv4_idle_burst = burst
        if burst is None or (burst.residents and tokens <= 8192):
            return await add(engine, request, prompt, parent_req, index, queue)

        # Mirror AsyncLLM._add_request up to its first await. Calling add()
        # again after the wait would register the same request twice.
        rid = request.request_id
        processor = engine.output_processor
        engine.check_admission(request_id=rid)
        processor.add_request(request, prompt, parent_req, index, queue)
        state = processor.request_states[rid]
        try:
            await burst.wait(tokens, queue)
        except BaseException:
            if processor.request_states.get(rid) is state:
                processor.abort_requests((rid,), internal=True)
            raise
        if processor.request_states.get(rid) is not state:
            return  # Already aborted, possibly with a new request using this ID.
        if queue.ready.is_set():  # Engine failure while waiting.
            processor.abort_requests((rid,), internal=True)
            return

        try:
            # SamplingParams.extra_args is carried by the existing Core wire.
            # Never change the caller's request or the output processor's params.
            if burst.rank_depth and request.sampling_params is not None:
                request = copy(request)
                params = request.sampling_params = copy(request.sampling_params)
                params.extra_args = {**(params.extra_args or {}), _IDLE_PREFILL: burst.rank_depth}
            await client.add_request_async(request)
        except BaseException:
            current = processor.request_states.get(rid)
            if current is state:
                processor.abort_requests((rid,), internal=True)
            if current is None or current is state:
                await _rollback_dispatch(client, rid, already_aborted=current is None)
            raise
        if engine.log_requests:
            logger.info("Added request %s.", rid)

    return enqueue


def _single_client_route(route):
    """Use exact local load between coordinator updates for standalone DP8."""
    from vllm.logger import init_logger

    logger = init_logger("vllm." + __name__)

    @wraps(route)
    def select(client, request):
        if not _supports_local_dp(client):
            return route(client, request)
        snapshot = client.lb_engines
        if (len(snapshot) != 8 or request.data_parallel_rank is not None
                or request.resumable or request.request_id in client.reqs_in_flight
                or any(usage > 0.5 for _, _, usage in snapshot)):
            return route(client, request)

        logger.info_once("V4 DP8 routing uses single-client in-flight counts")
        # Core takes max(inflight, waiting + running). A delayed snapshot
        # can count finished requests and leave a rank idle after a burst.
        # This synchronous call cannot interleave with the stats coroutine.
        # Let Core handle tie-breaking, affinity and in-flight bookkeeping.
        client.lb_engines = [[0, 0, usage] for _, _, usage in snapshot]
        try:
            return route(client, request)
        finally:
            client.lb_engines = snapshot

    return select


def ll_capacity(max_num_tokens, extra=None):
    # At most 64 requests per rank, each verifying five drafts and one target.
    # The 144 GiB profile can also dispatch 1024-token prefill steps via LL.
    limit = (extra or {}).get("dsv4_ll_capacity", 64 * 6)
    if type(limit) is not int or limit not in (64 * 6, 1024):
        raise ValueError("Expected dsv4_ll_capacity=384 or 1024")
    return min(max_num_tokens, limit)


def use_auto(cfg):
    _decode_grace_ms(cfg)
    extra = getattr(cfg, "additional_config", None)
    if not isinstance(extra, dict) or "dsv4_all2all_backend" not in extra:
        return False
    if extra["dsv4_all2all_backend"] != "deepep_auto":
        raise ValueError("Expected dsv4_all2all_backend=deepep_auto")
    block_k = extra.get("dsv4_decode_block_k", 256)
    if type(block_k) is not int or block_k not in (256, 512):
        raise ValueError("Expected dsv4_decode_block_k=256 or 512")
    if type(extra.get("dsv4_fp8_dispatch", False)) is not bool:
        raise ValueError("Expected boolean dsv4_fp8_dispatch")
    # LL can remap round-robin IDs, but HT dispatch assumes contiguous experts.
    if cfg.parallel_config.expert_placement_strategy != "linear":
        raise ValueError("V4 DeepEP auto requires expert_placement_strategy=linear")
    if not _local_kv(cfg) or cfg.scheduler_config.max_num_seqs > 64:
        raise ValueError("V4 DeepEP auto requires colocated IFB and at most 64 sequences")
    if not cfg.model_config.enforce_eager:
        compilation = cfg.compilation_config
        mode = compilation.cudagraph_mode
        # MRV2 bounds separate decode graphs by the query count. Mixed
        # graphs can use every capture size, including HT's CPU dispatch.
        if mode and mode.mixed_mode():
            capacity = ll_capacity(cfg.scheduler_config.max_num_batched_tokens, extra)
            sizes = compilation.cudagraph_capture_sizes
            largest = max(sizes) if sizes else compilation.max_cudagraph_capture_size
            if largest and largest > capacity:
                raise ValueError(
                    f"V4 DeepEP auto mixed graph capture exceeds LL capacity {capacity}. "
                    "Use FULL_DECODE_ONLY or reduce mixed capture sizes.")
    return True


def _validate_offload(cfg):
    offload = getattr(cfg, "offload_config", None)
    if offload is None:
        return

    # Match Core's create_offloader priority. Only the effective backend
    # participates, even when both sets of options are populated.
    backend = offload.offload_backend
    if backend == "auto":
        backend = "prefetch" if offload.prefetch.offload_group_size else "uva"
    if backend == "prefetch":
        prefetch = offload.prefetch
        group = prefetch.offload_group_size
        first_layer = group - prefetch.offload_num_in_group
        if not group or first_layer >= cfg.model_config.hf_config.num_hidden_layers:
            return
        params = prefetch.offload_params
        action = "prefetch"
    elif backend == "uva" and offload.uva.cpu_offload_gb > 0:
        # UVAOffloader can fall back to functional_call, replacing the
        # storage recorded by Channel-FP8 after packing.
        params = offload.uva.cpu_offload_params
        action = "offload"
    else:
        return

    # Both Core offloaders match whole segments on decoder-local names.
    for weight in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        name = f"ffn.experts.routed_experts.{weight}"
        if not params or any(f".{part}." in f".{name}." for part in params):
            raise ValueError(f"V4 decode cannot {action} packed expert parameter {name} ({backend})")


def validate(cfg, *, frontend=False):
    p = cfg.parallel_config
    spec = cfg.speculative_config
    if (not is_flash(cfg) or cfg.model_config.quantization != "compressed-tensors"
            or getattr(cfg.model_config.hf_config, "dspark_block_size", None) != 5):
        raise ValueError("Expected DeepSeek V4 Flash DSpark 5")
    if (not cfg.use_v2_model_runner or spec is None or spec.method != "dspark"
            or spec.num_speculative_tokens != 5 or cfg.lora_config
            or cfg.kernel_config.moe_backend != "deep_gemm" or not p.enable_expert_parallel
            or p.enable_eplb or p.enable_dbo or p.all2all_backend != "deepep_low_latency"
            or (p.data_parallel_size, p.tensor_parallel_size, p.pipeline_parallel_size,
                p.prefill_context_parallel_size, p.decode_context_parallel_size) != (8, 1, 1, 1, 1)):
        raise ValueError("Expected V4 DSpark MRV2 TP1 DP8 EP8 with DeepEP LL")
    use_auto(cfg)
    _validate_offload(cfg)
    cache = cfg.cache_config
    # EngineCore's ready handshake replaces block_size on the frontend
    # with the smallest KV group block (4 for Flash). Attention still uses
    # 256. Model construction must validate the original requested size.
    block_size = cache.block_size
    if frontend:
        effective = getattr(cache, "effective_attention_block_size", None)
        if effective is not None:
            block_size = effective
    if (cache.enable_prefix_caching or cache.swa_bounded_replay or block_size != 256
            or cache.cache_dtype not in ("fp8", "fp8_ds_mla")):
        raise ValueError("V4 DSpark requires FP8 KV, block 256, no prefix cache or SWA replay")


def is_active():
    return bool(_entries)


def check_health():
    if _dp_route is not None:
        from vllm.v1.engine.core_client import DPLBAsyncMPClient
        from vllm.v1.engine.async_llm import AsyncLLM
        if (DPLBAsyncMPClient.get_core_engine_for_request is not _dp_route
                or AsyncLLM._add_request is not _dp_add):
            raise ExtensionCommitError("Lost V4 decode DP routing")
    registry = _registry()
    for name, (_, cls) in _MODELS.items():
        owner = registry.models.get(name)
        if owner is None or owner is not _entries.get(name) or _key(owner) != (_MODULE, cls):
            raise ExtensionCommitError(f"Lost V4 decode registration for {name}")


def activate(context):
    global _dp_route, _dp_add
    if ENTRY not in context.requested_extensions and CAPABILITY not in context.requested_capabilities:
        raise RuntimeError("V4 decode must be explicitly selected")
    if (dsv4_prefill.ENTRY in context.requested_extensions
            or dsv4_prefill.CAPABILITY in context.requested_capabilities):
        raise ValueError("V4 prefill and decode require separate processes")
    if _entries:
        return check_health()
    registry = _registry()
    for name, (native, _) in _MODELS.items():
        if _key(registry.models.get(name)) != ("vllm.models.deepseek_v4", native):
            raise RuntimeError(f"Refusing to replace foreign {name} registration")
    try:
        for name, (_, cls) in _MODELS.items():
            registry.register_model(name, f"{_MODULE}:{cls}")
            _entries[name] = registry.models[name]
        if os.getenv("HCU_VLLM_DSV4_EXACT_DP_LOAD") == "1":
            from vllm.v1.engine.core_client import DPLBAsyncMPClient
            from vllm.v1.engine.async_llm import AsyncLLM
            _dp_add = _align_idle_burst(AsyncLLM._add_request)
            AsyncLLM._add_request = _dp_add
            _dp_route = _single_client_route(DPLBAsyncMPClient.get_core_engine_for_request)
            DPLBAsyncMPClient.get_core_engine_for_request = _dp_route
        check_health()
    except BaseException as exc:
        raise ExtensionCommitError("Failed to register standalone V4 decode") from exc


def extension_spec():
    return ExtensionSpec(name="das-hcu-dsv4-decode", api_version=1, priority=104,
                         capabilities=frozenset({CAPABILITY}), activate=activate,
                         check_health=check_health, **dsv4_prefill._ROLE_OPTIONS)
