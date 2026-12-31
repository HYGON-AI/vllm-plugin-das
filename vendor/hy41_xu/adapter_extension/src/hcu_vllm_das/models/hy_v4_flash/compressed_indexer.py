# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash coarse-only gated IndexPool with bounded paged FP8 scoring."""

import torch
import torch.nn.functional as F
from torch import nn

from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from . import index_fusion as _d8_index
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
from .indexpool_deepgemm import report_deepgemm, resolve_deepgemm, score_deepgemm
from .indexpool_scored_prefix import resolve_scored_prefix, score_prefix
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
    p = config.parallel_config
    if (opts["hyv4_flash_dynamic_indexpool"] is not True
            or opts.get("hy4_flash_supernode16") is not True
            or not is_hcu_platform() or not p.enable_expert_parallel
            or p.prefill_context_parallel_size != 16
            or (p.tensor_parallel_size, p.data_parallel_size,
                p.pipeline_parallel_size, p.decode_context_parallel_size) != (1, 1, 1, 1)
            or getattr(config.kv_transfer_config, "kv_role", None) != "kv_producer"):
        raise ValueError("Dynamic IndexPool requires the HCU PCP16/EP16 producer")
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
    logger.info_once("Flash P16 IndexPool runtime width and row strides verified")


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
        self._d106_prefix = prefix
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
        self._dg_mqa = resolve_deepgemm(vllm_config, self)
        self._prefix_scorer = resolve_scored_prefix(vllm_config, self)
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
        cache_keys, cache_positions = keys, positions
        if km.pcp is not None:
            from vllm.v1.attention.ops.pcp import pcp_causal_gather

            cache_keys = pcp_causal_gather(keys, km.pcp)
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
            from .approved import GOOD
            choice=GOOD.get(raw.shape[0])
            if (choice is not None and context.additional_kwargs.get('d8_score_limit',0)
                    and km.pcp is None and raw.is_cuda and raw.dtype==torch.bfloat16
                    and raw.shape[1:]==(4,128) and raw.is_contiguous()
                    and self.key_value_projection.weight.shape==(128,128)
                    and self.key_gate_projection.weight.shape==(128,128)
                    and self.key_value_projection.bias is None and self.key_gate_projection.bias is None
                    and self.key_value_projection.weight.dtype==self.key_gate_projection.weight.dtype==torch.float32
                    and self.intra_group_ape.dtype==self.key_norm.weight.dtype==torch.float32
                    and self.intra_group_ape.is_contiguous() and self.key_norm.weight.is_contiguous()
                    and abs(self.eps-1.e-5)<1.e-12):
                from .pool46 import run as fuse_pool
                merge,config=choice
                x46=raw.float()
                if merge:
                    # Private inference-only bank, populated by the warmup for each loaded module.
                    if not hasattr(self,'_d8_pair46'):
                        if torch.cuda.is_current_stream_capturing():raise RuntimeError("V46 missing weight warmup")
                        self._d8_pair46=torch.cat([self.key_value_projection.weight.detach(),self.key_gate_projection.weight.detach()],dim=0)
                    packed46=torch.nn.functional.linear(x46,self._d8_pair46)
                    values,gates=packed46.chunk(2,dim=-1)
                else:
                    values=self.key_value_projection(x46)
                    gates=self.key_gate_projection(x46)
                pooled=fuse_pool(values,gates,self.intra_group_ape,self.key_norm.weight,self.eps,config)
                if torch.cuda.is_current_stream_capturing():_d8_index._hit('pool46_rows_'+str(tokens))
            else:
                values=self.key_value_projection(raw.float())
                gates=self.key_gate_projection(raw.float())
                pooled=gated_pool(values,gates,self.intra_group_ape,self.key_norm.weight,self.eps).bfloat16()
            cfg45=self.rope_parameters
            if (context.additional_kwargs.get('d8_score_limit',0) and km.pcp is None
                    and not self.use_mx_scales and self.rope_dim==64
                    and cfg45.get('rope_type','default')=='default'
                    and cfg45.get('rope_theta')==10000000
                    and self.max_model_len in (262144,1048576)
                    and group_positions.dtype==torch.int64
                    and (group_positions.ndim==1 or (group_positions.ndim==2
                         and group_positions.shape[0]==3 and cfg45.get('mrope_interleaved',True)
                         and tuple(cfg45.get('mrope_section',()))==(12,10,10)))
                    and pooled.dtype==torch.bfloat16 and pooled.is_contiguous() and pooled.shape[1:]==(128,)
                    and pooled.is_cuda):
                from .key45 import run
                quant,scales=run(pooled,group_positions,10000000.,self.max_model_len,(True,1))
                if torch.cuda.is_current_stream_capturing():
                    _d8_index._hit('key45_rows_'+str(tokens))
            else:
                quant,scales=fwht_quantize(rotate_indexer(pooled,group_positions,self.rope_dim,cfg45))
            if self.use_mx_scales:
                scales = (scales.view(torch.int32) >> 23) * 0x01010101
            from .writer116 import accepts as check116, write as write116
            if (tokens==48 and self.ratio==4 and km.pcp is None
                    and km.write_metadata is None and context.additional_kwargs.get("d8_score_limit",0)
                    and check116(cache,write_km.block_table,group_owner,groups,group_live,quant,scales)):
                write116(cache,write_km.block_table,group_owner,groups,group_live,quant,scales)
                if torch.cuda.is_current_stream_capturing() and not getattr(self,"_marked116",False):
                    self._marked116=True
                    print("D116_WRITE_POOL",tokens,groups.numel(),cache.stride(0),self._d106_prefix,flush=True)
            else:
                write_pool(
                    cache, write_km.block_table, group_owner, groups, group_live, quant, scales
                )
        write_tails(
            cache_keys, cache_positions, tail, write_tm.block_table,
            write_km.query_start_loc, write_km.seq_lens,
        )
        if tokens == 0:
            return output
        # In stock vLLM 0.33 MRV2, the graph owner uses mode NONE while
        # recording a FULL graph. The read-only tables are forward-local.
        reuse = (km.pcp is None and tokens<=128 and km.write_metadata is None
                 and context.cudagraph_runtime_mode!=CUDAGraphMode.PIECEWISE)
        if reuse and torch.cuda.is_current_stream_capturing():
            _d8_index._hit("index_capture")
        if reuse:
            owner, logical, upper, live = _d8_index.metadata(
                context, km, tokens, self.ratio, prepare_query_metadata)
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
        pos = positions[..., :tokens]
        cfg = self.rope_parameters
        weighted117=None
        if (reuse and self.rope_dim==64 and cfg.get('rope_type','default')=='default'
                and query.is_cuda and query.dtype==torch.bfloat16 and self.num_heads==16
                and query.shape==(tokens,16,128) and query.stride(-1)==1
                and (pos.ndim==1 or (pos.ndim==2 and pos.shape[0]==3 and
                     cfg.get("mrope_interleaved",True) and tuple(cfg.get("mrope_section",()))==(12,10,10)))):
            cs = _d8_index.factors(context,pos,cfg.get('rope_theta',10000.))
            if (tokens==48 and km.pcp is None and self.group_budget==511
                    and self.ratio==4 and not self.use_mx_scales and context.additional_kwargs.get('d8_score_limit',0)):
                raw117=self.head_weight_projection(hidden_states)[0][:tokens]
                if raw117.dtype==torch.bfloat16 and raw117.shape==(48,16) and raw117.is_contiguous():
                    from .weight117 import weighted117 as apply117
                    quant_q,scales_q,weighted117=apply117(query,cs,raw117)
                    if torch.cuda.is_current_stream_capturing() and not getattr(self,'_hit117',False):
                        print('D117_SCALE_M48',self._d106_prefix,flush=True)
                        self._hit117=True
                else:
                    quant_q,scales_q=_d8_index.rotated(query,cs)
            else:
                quant_q,scales_q=_d8_index.rotated(query,cs)
        else:
            query=rotate_indexer(query,pos,self.rope_dim,cfg)
            quant_q, scales_q=fwht_quantize(query.reshape(-1,128).bfloat16())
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
                self.logits_budget // width, select_groups,
            )
            if calls:
                report_deepgemm(cache.stride(0), tokens, width)
            output[:tokens].copy_(expand_groups(selected, logical, self.ratio, active=live))
            return output
        # Direct scoring is reserved for guarded FULL captures. Each row
        # reads its original int32 causal end. No per-query block table copy.
        limit16=context.additional_kwargs.get('d8_score_limit',0)
        if (limit16 and self.num_heads==16 and km.pcp is None and self.group_budget==511
                and not self.use_mx_scales and self.ratio==4 and 0<tokens<=96
                and limit16<=self.max_model_len and limit16%(4*POOL_PAGE_SIZE)==0
                and self.logits_budget>=tokens*(limit16//4)):
            from .mqa16 import supports,score
            from .mqa_plan import PICK
            width16=limit16//4
            q16=quant_q.reshape(tokens,16,128)
            group=PICK.get((tokens,width16),0)
            if group:
                if weighted117 is not None:
                    w16=weighted117
                else:
                    w16=self.head_weight_projection(hidden_states)[0][:tokens].float()
                    w16=w16*(self.num_heads**-0.5*128**-0.5)
                    w16=w16*scales_q.reshape(tokens,16)
                if supports(q16,cache,w16,upper,km.block_table,owner,width16,group):
                    if torch.cuda.is_current_stream_capturing():
                        _d8_index._hit('h16_page_stride_'+str(cache.stride(0)))
                    if (group==3 and (tokens,width16) in ((6, 32768), (6, 98304), (12, 32768), (12, 98304), (18, 32768), (18, 98304), (24, 32768), (24, 98304), (30, 32768), (30, 98304), (36, 32768), (36, 98304), (42, 32768), (42, 98304), (48, 32768), (48, 98304), (54, 32768), (54, 98304), (60, 32768), (60, 98304), (66, 32768), (66, 98304), (72, 32768), (72, 98304), (78, 32768), (78, 98304), (84, 32768), (84, 98304), (90, 32768), (90, 98304), (96, 32768), (96, 98304))
                            and output[:tokens].shape==(tokens,2048) and output[:tokens].is_contiguous()
                            and logical.is_contiguous() and live.is_contiguous()):
                        from .scores import score as mapped
                        from .finish import choose
                        if tokens==12 and width16 in (32768,98304):
                            from .mqa106 import execute
                            execute(q16,cache,w16,upper,km.block_table,owner,width16,
                                    logical,live,output[:tokens],self._d106_prefix)
                        else:
                            key_scores=mapped(q16,cache,w16,upper,km.block_table,owner,width16,group)
                            choose(key_scores,upper,logical,live,output[:tokens])
                            if torch.cuda.is_current_stream_capturing():
                                _d8_index._hit('fused_index19_'+str(tokens))
                    else:
                        logits=score(q16,cache,w16,upper,km.block_table,owner,width16,group)
                        recalled=select_groups(logits,upper,self.group_budget)
                        output[:tokens].copy_(expand_groups(recalled,logical,self.ratio,active=live))
                    if torch.cuda.is_current_stream_capturing():
                        _d8_index._hit('h16_mqa_'+str(tokens)+'_g'+str(2 if tokens==12 and width16==32768 else group))
                    return output
            if torch.cuda.is_current_stream_capturing() and tokens in (48,54):
                _d8_index._hit('h16_miss_'+str((tokens,cache.stride(),q16.dtype,km.block_table.shape,km.block_table.stride(),owner.dtype)))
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
        limit=context.additional_kwargs.get('d8_score_limit',0)
        if limit:
            if km.pcp is not None or limit>=self.max_model_len or limit<=(self.group_budget+1)*self.ratio:
                raise RuntimeError("unsupported score graph")
            # Only the right-hand tail of the temporary score allocation is
            # smaller. All real KV pages, active rows and causal bounds survive.
            score_max_seq_len=limit
            if torch.cuda.is_current_stream_capturing():
                _d8_index._hit("score_bank_"+str(limit))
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
        if (self._prefix_scorer is not None and not use_aiter and not use_lightop
                and km.pcp is not None and km.block_table.shape[0] == km.seq_lens.numel()
                and context.cudagraph_runtime_mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)):
            selected = score_prefix(
                self._prefix_scorer, quant_q, cache, weights, km.block_table,
                owner, upper, width, chunk,
            )
            if selected is not None:
                logger.info_once("Flash P16 IndexPool prefix selector=%s stride=%d",
                                 self._prefix_scorer[0], cache.stride(0))
                output[:tokens].copy_(expand_groups(selected, logical, self.ratio, active=live))
                return output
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
