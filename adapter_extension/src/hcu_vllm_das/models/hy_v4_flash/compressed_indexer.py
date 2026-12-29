# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash coarse-only gated IndexPool with bounded paged FP8 scoring."""

import os

import torch
import torch.nn.functional as F
from torch import nn

from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.utils.deep_gemm import (
    mqa_logits_mx_inputs,
    mqa_logits_use_mx_scales,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units
from .runtime import (
    get_paged_mqa_provider,
    is_hcu_platform,
)

from .indexpool_cache import (
    POOL_PAGE_SIZE,
    IndexPoolCache,
    IndexPoolMetadata,
    validate_indexpool_parallelism,
)
from .indexpool_ops import (
    expand_groups,
    fwht_quantize,
    gated_pool,
    rotate_indexer,
    select_groups,
    unpruned_indices,
    write_pool,
)
from .indexpool_prepare import prepare_pool_groups, prepare_query_metadata, write_tails
from .fullgraph_banks import scoring_max_seq_len
from .pcp_index_step import begin as begin_index_step, resolve_order
from .indexpool_dynamic_gate import dynamic_indexpool_topology
from .indexpool_deepgemm import report_deepgemm, resolve_deepgemm, score_deepgemm
from .indexpool_select_into import resolve_select_into
from .long_prefill_mqa_lightop import (
    LIGHTOP_QUERY_CHUNK, resolve_lightop_scorer, use_lightop_scorer,
)
from .long_prefill_mqa_aiter import (
    compact_prefill_pages, resolve_aiter_prefill_scorer, use_aiter_prefill_scorer,
)
from vllm.logger import init_logger

logger = init_logger(__name__)


def _check_dynamic_indexpool(config):
    """Catch a worker that picked up the stock adapter before graph warmup."""
    opts = getattr(config, "additional_config", None) or {}
    if not opts.get("hyv4_flash_dynamic_indexpool", False):
        return
    topology = dynamic_indexpool_topology(
        config,
        ep8_opt_in=os.environ.get("HCU_HY4_FLASH_DYNAMIC_INDEXPOOL_EP8") == "1",
    )
    if not is_hcu_platform() or topology is None:
        raise ValueError("Dynamic IndexPool requires an opted-in HCU "
                         "PCP16/EP16 or PCP8/EP8 producer")
    from hcu_adapter.kernels._paged_mqa_mask_triton import _owned_logits_mask
    from hcu_adapter.kernels.indexer_topk_lightop import (
        _indexpool_top511_output, _topk_live_scores,
    )

    for kernel, dynamic in (
        (_owned_logits_mask, {"WIDTH", "S0"}),
        (_topk_live_scores, {"WIDTH", "PITCH", "XROW"}),
        (_indexpool_top511_output, {"WIDTH", "XROW"}),
    ):
        if (not dynamic.issubset(kernel.do_not_specialize or ())
                or not dynamic.issubset(kernel.do_not_specialize_on_alignment or ())
                or any(kernel.arg_names[i] in dynamic for i in kernel.constexprs)):
            raise RuntimeError("IndexPool runtime scalar kernels missing in P worker")
    logger.info_once("Flash %s IndexPool runtime width and row strides verified",
                     topology.upper())


class FlashCompressedIndexer(nn.Module):
    def __init__(self, vllm_config, config, topk_indices_buffer, prefix):
        super().__init__()
        validate_indexpool_parallelism(vllm_config)
        _check_dynamic_indexpool(vllm_config)
        self._paged_metadata, self._paged_logits = get_paged_mqa_provider()
        self.use_mx_scales = not is_hcu_platform() and mqa_logits_use_mx_scales()
        self.ratio = config.compressed_indexer_compress_ratio
        self.group_budget = config.compressed_indexer_group_topk - 1
        self.num_heads = config.compressed_indexer_num_attention_heads
        if not 1 <= self.num_heads <= 64:
            raise ValueError("IndexPool requires 1..64 scoring heads")
        self.rope_dim = config.qk_rope_head_dim
        self.rope_parameters = config.rope_parameters
        self.eps = config.rms_norm_eps
        self.topk_indices_buffer = topk_indices_buffer
        self.max_model_len = vllm_config.model_config.max_model_len
        self._hcu_fullgraph_capture_bound = None
        self._hcu_fullgraph_scoring_bound = None
        self.logits_budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024 // 4
        for name, input_size, output_size in (
            ("query_projection", config.q_lora_rank, self.num_heads * 128),
            ("head_weight_projection", config.hidden_size, self.num_heads),
            ("token_key_projection", config.hidden_size, 128),
        ):
            setattr(
                self,
                name,
                ReplicatedLinear(
                    input_size,
                    output_size,
                    bias=False,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.{name}",
                ),
            )
        self.token_key_norm = nn.RMSNorm(128, eps=self.eps)
        self.key_value_projection = nn.Linear(128, 128, bias=False, dtype=torch.float32)
        self.key_gate_projection = nn.Linear(128, 128, bias=False, dtype=torch.float32)
        self.key_norm = nn.RMSNorm(128, eps=self.eps, dtype=torch.float32)
        self.intra_group_ape = nn.Parameter(
            torch.empty(self.ratio, 128, dtype=torch.float32)
        )
        self.k_cache = IndexPoolCache(
            f"{prefix}.k_cache", vllm_config.cache_config, self.ratio
        )
        self.tail_cache = IndexPoolCache(
            f"{prefix}.tail_cache",
            vllm_config.cache_config,
            self.ratio,
            tail=True,
        )
        self.num_sms = num_compute_units()
        self.varlen = self.use_mx_scales
        self._index_order = resolve_order(vllm_config, config.layer_types, prefix)
        self._dg_mqa = resolve_deepgemm(vllm_config, self)
        self._dg_select_into = resolve_select_into() if self._dg_mqa is not None else None
        self._lightop_prefill_scorer = (
            resolve_lightop_scorer(vllm_config, self.num_heads, self.ratio)
            if is_hcu_platform() and not self.use_mx_scales else None
        )
        self._aiter_prefill_scorer = (
            resolve_aiter_prefill_scorer(vllm_config, self.num_heads, self.ratio)
            if is_hcu_platform() and not self.use_mx_scales else None
        )

    def forward(self, hidden_states, q_c, positions, rope=None):
        output = self.topk_indices_buffer[: hidden_states.shape[0]]
        output.fill_(-1)
        context = get_forward_context()
        metadata = context.attn_metadata
        if metadata is None:
            return output
        if not isinstance(metadata, dict):
            raise TypeError("IndexPool requires per-layer metadata")
        km = metadata[self.k_cache.prefix]
        tm = metadata[self.tail_cache.prefix]
        if not isinstance(km, IndexPoolMetadata) or not isinstance(
            tm, IndexPoolMetadata
        ):
            raise TypeError("IndexPool cache metadata has an incompatible type")
        tokens = km.num_actual_tokens
        if km.write_metadata is None and (tokens == 0 or km.seq_lens.numel() == 0):
            return output
        keys = self.token_key_norm(
            self.token_key_projection(hidden_states)[0]
        ).bfloat16()
        cache, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache
        write_km, write_tm = km.write_metadata or km, tm.write_metadata or tm
        step = None
        cache_keys, cache_positions = keys, positions
        if km.pcp is not None:
            from vllm.v1.attention.ops.pcp import pcp_causal_gather

            cache_keys = pcp_causal_gather(keys, km.pcp)
            if (self._index_order is not None
                    and context.cudagraph_runtime_mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
                    and not torch.cuda.is_current_stream_capturing()):
                step = begin_index_step(context, self._index_order, positions, km.pcp,
                                        torch.cuda.current_stream(positions.device).cuda_stream,
                                        pcp_causal_gather)
                cache_positions = step.positions
            else:
                cache_positions = pcp_causal_gather(
                    positions.movedim(-1, 0), km.pcp
                ).movedim(0, -1)
        (
            raw,
            group_positions,
            group_owner,
            groups,
            group_live,
        ) = prepare_pool_groups(
            cache_keys,
            cache_positions,
            tail,
            write_tm.block_table,
            write_km.query_start_loc,
            write_km.seq_lens,
            write_km.num_actual_tokens,
            self.ratio,
        )
        if raw.shape[0]:
            values = self.key_value_projection(raw.float())
            gates = self.key_gate_projection(raw.float())
            pooled = gated_pool(
                values, gates, self.intra_group_ape, self.key_norm.weight, self.eps
            ).bfloat16()
            quant, scales = fwht_quantize(
                rotate_indexer(
                    pooled, group_positions, self.rope_dim, self.rope_parameters
                )
            )
            if self.use_mx_scales:
                scales = (scales.view(torch.int32) >> 23) * 0x01010101
            write_pool(
                cache, write_km.block_table, group_owner, groups, group_live, quant, scales
            )
        write_tails(
            cache_keys, cache_positions, tail, write_tm.block_table,
            write_km.query_start_loc, write_km.seq_lens,
        )
        if tokens == 0:
            return output
        if step is not None:
            owner, logical, upper, live = step.query(prepare_query_metadata, km, self.ratio)
        else:
            owner, logical, upper, live = prepare_query_metadata(
                km.query_start_loc, km.seq_lens, tokens, self.ratio
            )
        # With no group pruning the sorted group expansion is exactly the
        # causal range [0, position]. Keep ALL cache writes above this branch:
        # a later decode can cross the boundary and need the scoring path.
        # FULL graph replay must use the static capture bound, not the first
        # replay's sequence length. No GPU lengths are copied to the host.
        max_seq_len = (
            self._hcu_fullgraph_capture_bound
            if self._hcu_fullgraph_capture_bound is not None
            else (
                self.max_model_len
                if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
                else km.max_seq_len
            )
        )
        if (self._hcu_fullgraph_scoring_bound is None
                and max_seq_len <= (self.group_budget + 1) * self.ratio):
            output[:tokens].copy_(
                unpruned_indices(logical, output.shape[1], active=live)
            )
            return output
        query = self.query_projection(q_c)[0][:tokens].reshape(
            tokens, self.num_heads, 128
        )
        query = rotate_indexer(
            query, positions[..., :tokens], self.rope_dim, self.rope_parameters
        )
        quant_q, scales_q = fwht_quantize(query.reshape(-1, 128).bfloat16())
        if (self._dg_mqa is not None and km.pcp is not None
                and context.cudagraph_runtime_mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
                and not torch.cuda.is_current_stream_capturing()):
            # Use the actual 16 heads. Keep the original 32-head padding below
            # for the stock provider, including FULL graph replay.
            width = cdiv(scoring_max_seq_len(self, max_seq_len),
                         self.ratio * POOL_PAGE_SIZE) * POOL_PAGE_SIZE
            weights = self.head_weight_projection(hidden_states)[0][:tokens].float()
            weights = weights * (self.num_heads**-0.5 * 128**-0.5)
            weights = weights * scales_q.reshape(tokens, self.num_heads)
            selected, calls = score_deepgemm(
                self._dg_mqa, quant_q.reshape(tokens, 1, self.num_heads, 128),
                cache, weights.contiguous(), km.block_table, owner, upper, width,
                self.logits_budget // width, select_groups, step=step,
                select_into=self._dg_select_into,
            )
            if calls:
                report_deepgemm(cache.stride(0), tokens, width)
            output[:tokens].copy_(expand_groups(selected, logical, self.ratio, active=live))
            return output
        heads = 32 if self.num_heads <= 32 else 64
        quant_q = F.pad(
            quant_q.view(torch.uint8).reshape(tokens, self.num_heads, 128),
            (0, 0, 0, heads - self.num_heads),
        ).view(torch.float8_e4m3fn)
        weights = self.head_weight_projection(hidden_states)[0][:tokens].float()
        weights = weights * (self.num_heads**-0.5 * 128**-0.5)
        weights = F.pad(
            weights * scales_q.reshape(tokens, self.num_heads),
            (0, heads - self.num_heads),
        )
        quant_q = quant_q[:, None]
        mx_scales = None
        if self.use_mx_scales:
            mx_scales, weights = mqa_logits_mx_inputs(quant_q, None, weights)
        score_max_seq_len = scoring_max_seq_len(self, max_seq_len)
        width = max(
            POOL_PAGE_SIZE,
            cdiv(score_max_seq_len, self.ratio * POOL_PAGE_SIZE) * POOL_PAGE_SIZE,
        )
        if self.logits_budget < width:
            raise ValueError("IndexPool logits budget cannot hold a single scoring row")
        chunk = max(1, self.logits_budget // width)
        scorer = self._lightop_prefill_scorer
        use_lightop = use_lightop_scorer(
            scorer, get_forward_context().cudagraph_runtime_mode, cache,
            km.block_table, tokens, width,
        )
        aiter_scorer = self._aiter_prefill_scorer
        use_aiter = use_aiter_prefill_scorer(
            aiter_scorer, get_forward_context().cudagraph_runtime_mode, cache,
            km.block_table, tokens, width,
        )
        if not use_aiter and tokens >= 2048:
            logger.debug_once(
                "Flash AITER prefill not admitted: mode=%s tokens=%d width=%d stride=%s available=%s",
                get_forward_context().cudagraph_runtime_mode, tokens, width,
                cache.stride(), aiter_scorer is not None,
            )
        score_table = km.block_table
        if use_aiter:
            score_cache, score_table = compact_prefill_pages(cache, score_table, width)
            logger.info_once(
                "HYV4 long prefill uses AITER paged MQA (page stride=%d, tokens=%d, width=%d)",
                cache.stride(0), tokens, width,
            )
        if use_lightop:
            chunk = min(chunk, LIGHTOP_QUERY_CHUNK)
            # Core shares the IndexPool metadata across the layers of this group.
            # The schedule depends on its lengths and row bounds, not layer KV.
            schedules = context.additional_kwargs.setdefault("hcu_hyv4_lightop_mqa_schedules", {})
            stream = torch.cuda.current_stream(quant_q.device)
            schedule_prefix = (id(km), quant_q.device, stream.cuda_stream, self.ratio)
            logger.info_once("HYV4 long prefill uses LightOp paged MQA (chunk=%d)", chunk)
        for begin in range(0, tokens, chunk):
            end = min(tokens, begin + chunk)
            bounds = upper[begin:end]
            lengths = bounds.clamp_min(1).int()[:, None].contiguous()
            table = score_table[owner[begin:end]]
            if use_aiter:
                logits = aiter_scorer(
                    quant_q[begin:end], score_cache, weights[begin:end],
                    lengths.reshape(-1), table.contiguous(), width, clean_logits=True,
                )
            elif use_lightop:
                logits = scorer(quant_q[begin:end], cache.unsqueeze(2), weights[begin:end],
                                lengths, table, width, schedules,
                                (*schedule_prefix, begin, end))
            else:
                indices = owner[begin:end].int().contiguous() if self.varlen else None
                schedule = self._paged_metadata(
                    lengths, POOL_PAGE_SIZE, self.num_sms, indices=indices
                )
                logits = self._paged_logits(
                    (
                        quant_q[begin:end],
                        mx_scales[begin:end] if mx_scales is not None else None,
                    ),
                    cache.unsqueeze(2),
                    weights[begin:end],
                    lengths,
                    table,
                    schedule,
                    max_model_len=width,
                    indices=indices,
                )
            recalled = select_groups(logits, bounds, self.group_budget)
            output[begin:end].copy_(
                expand_groups(
                    recalled,
                    logical[begin:end],
                    self.ratio,
                    active=live[begin:end],
                )
            )
        return output
