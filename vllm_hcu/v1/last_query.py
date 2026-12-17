# SPDX-License-Identifier: Apache-2.0
"""Last-layer query pruning for the Qwen3.5 MoE V2 generation runner."""
from contextlib import contextmanager
from contextvars import ContextVar
import logging

import numpy as np
import torch

_LOG = logging.getLogger("vllm.hcu.last_query")
_PLAN = ContextVar("qwen_last_query", default=None)
_TILE = 64
_calls = 0


@contextmanager
def step_scope():
    token = _PLAN.set(None)
    try:
        yield
    finally:
        _PLAN.reset(token)


def bind_batch(runner, batch):
    """V2 samples query_end-1 when there are no drafts or prompt logprobs."""
    _PLAN.set(None)
    if batch.num_tokens < 4096 or not batch.has_prefill:
        return
    cfg = runner.model_config
    text = cfg.hf_text_config
    pc = runner.parallel_config
    n = batch.num_reqs
    if not (
        cfg.runner_type == "generate"
        and cfg.hf_config.architectures == ["Qwen3_5MoeForConditionalGeneration"]
        and text.num_hidden_layers == 40
        and text.layer_types[-1] == "full_attention"
        and pc.tensor_parallel_size == pc.pipeline_parallel_size == 1
        and pc.data_parallel_size == pc.prefill_context_parallel_size == 1
        and pc.decode_context_parallel_size == 1
        and runner.speculative_config is None and runner.speculator is None
        and runner.pooling_runner is None and runner.lora_config is None
        and runner.routed_experts_capturer is None and runner.ubatch_runner is None
        and runner.vllm_config.kv_transfer_config is None
        and not runner.use_aux_hidden_state_outputs
        and batch.num_draft_tokens == 0 and batch.num_draft_tokens_per_req is None
        and n == batch.num_reqs_after_padding and 0 < n <= 64
        and batch.logits_indices.shape == (n,)
        and np.all(np.diff(batch.cu_num_logits_np) == 1)
    ):
        return
    worker = runner.prompt_logprobs_worker
    if worker is None or worker.uses_prompt_logprobs[batch.idx_mapping_np].any():
        return
    offsets = tuple(map(int, batch.query_start_loc_np))
    if (len(offsets) != n + 1 or offsets[0] != 0
            or offsets[-1] != batch.num_tokens
            or any(a >= b for a, b in zip(offsets, offsets[1:]))):
        return
    _PLAN.set((batch.query_start_loc, offsets))


def select_prefill(impl, layer, meta, query, output, fa_func):
    plan = _PLAN.get()
    if plan is None or getattr(layer, "layer_name", "") not in (
        "language_model.model.layers.39.self_attn.attn",
        "model.language_model.model.layers.39.self_attn.attn",
    ):
        return fa_func
    cu, offsets = plan
    d = meta.num_decodes
    if not (
        0 <= d < meta.num_reqs == len(offsets) - 1
        and meta.num_decode_tokens == offsets[d] == d
        and meta.num_actual_tokens == offsets[-1]
        and meta.query_start_loc.data_ptr() == cu.data_ptr()
        and meta.max_query_len >= 4096 and meta.causal is True
        and meta.sliding_window in (None, (-1, -1))
        and impl.sliding_window == (-1, -1)
        and impl.kv_sharing_target_layer_name is None
        and impl.kv_cache_dtype in ("auto", "bfloat16")
        and impl.sinks is None and impl.alibi_slopes is None
        and impl.logits_soft_cap == 0 and impl.num_kv_heads == 2
        and query.shape[1:] == (16, 256) and query.shape == output.shape
        and query.dtype == output.dtype == torch.bfloat16
        and query.is_cuda and not query.requires_grad
        and torch.cuda.get_device_properties(query.device).gcnArchName.startswith("gfx936")
        and not torch.cuda.is_current_stream_capturing()
    ):
        return fa_func
    return _prefill_call(fa_func, tuple(i - d for i in offsets[d:]))


def _prefill_call(fn, offsets):
    # Keep the complete last tile. This preserves right-aligned causal attention
    # with the existing varlen kernels, including the contiguous direct-KV case.
    def call(**kw):
        global _calls
        if kw["max_seqlen_q"] < 4096:
            return fn(**kw)  # leading Decode
        q, out = kw["q"], kw["out"]
        bounds = [(max(a, b - _TILE), b) for a, b in zip(offsets, offsets[1:])]
        if q.shape[0] != offsets[-1] or out.shape != q.shape:
            return fn(**kw)
        sliced = torch.cat([q[a:b] for a, b in bounds])
        cu = kw["cu_seqlens_q"]
        sizes = (cu[1:] - cu[:-1]).clamp_max(_TILE)
        new_cu = torch.cat((cu[:1], sizes.cumsum(0, dtype=cu.dtype)))
        tmp = torch.empty_like(sliced)
        kw.update(q=sliced, cu_seqlens_q=new_cu, max_seqlen_q=_TILE, out=tmp)
        ret = fn(**kw)
        if isinstance(ret, tuple):
            ret = ret[0]
        if ret is not None:
            tmp = ret
        # The rest of this decoder block and the final norm are row-local.
        # Explicitly initialize unused rows, including on workspace reuse.
        out.zero_()
        pos = 0
        for a, b in bounds:
            out[a:b].copy_(tmp[pos:pos + b - a])
            pos += b - a
        _calls += 1
        if _calls == 1 or _calls % 100 == 0:
            _LOG.info("HCU last-query prefill count=%d rows=%d kept=%d",
                      _calls, offsets[-1], pos)
        return out
    return call
