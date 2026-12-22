# SPDX-License-Identifier: Apache-2.0
"""Use Core's pooled GLM indexer on gfx936 without advertising CDNA support."""
import torch
from vllm.models.glm5next.amd import sparse_indexer as native
from vllm.platforms import current_platform

from .environment import optional_custom_ops_allowed
from .moe.int8_experts import _device_architecture


def _eligible(cfg):
    if (cfg is None or current_platform.device_name != "hcu"
            or not optional_custom_ops_allowed() or cfg.speculative_config is not None):
        return False
    model = cfg.model_config
    text = model.hf_text_config
    p = cfg.parallel_config
    return (
        getattr(text, "model_type", None) == "glm5_next_text"
        and text.index_kpool == 4 and text.index_kpool_compress
        and text.index_head_dim == 128 and text.index_n_heads == 32
        and text.index_topk == 2048 and model.dtype == torch.bfloat16
        # Core sizes the pooled index from max_pool_len, including long
        # contexts. The unpooled HIP entry requires global AITER even here.
        and p.tensor_parallel_size == 8
        and p.data_parallel_size == p.pipeline_parallel_size == 1
        and p.prefill_context_parallel_size == p.decode_context_parallel_size == 1
        and _device_architecture() == "gfx936"
        and not native.rocm_aiter_ops.is_enabled()
    )


class HcuGlm5NextKpool(native.SparseAttnIndexerKpool):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._hcu_kpool = (
            self.tail_cache is not None and not self.use_fp4_cache
            and not self.skip_k_cache_insert and self.topk_backend == "auto"
            and self.quant_block_size == self.head_dim == 128
            and self.topk_tokens == 2048 and self.scale_fmt == "ue8m0"
            and _eligible(native.get_current_vllm_config_or_none())
        )
        if self._hcu_kpool:
            native.logger.info_once("HCU gfx936 GLM5Next using Core FP8 Kpool indexer")

    def forward_hip(self, hidden_states, q_quant, k, weights, *, gate_score=None,
                    compress_ape=None, index_kpool=1, positions=None):
        if not self._hcu_kpool or index_kpool != 4 or not isinstance(q_quant, torch.Tensor):
            return super().forward_hip(
                hidden_states, q_quant, k, weights, gate_score=gate_score,
                compress_ape=compress_ape, index_kpool=index_kpool, positions=positions,
            )
        # Only the unpooled branch calls the AITER-specific indexer op.
        # Core owns compression, tail updates, logits, top-k and graph breaks.
        return native.sparse_attn_indexer_kpool(
            hidden_states, self.k_cache.prefix, self.k_cache.kv_cache,
            q_quant, None, k, weights, self.quant_block_size, self.scale_fmt,
            self.topk_tokens, self.head_dim, self.max_pool_len, self.max_total_seq_len,
            self.topk_indices_buffer, self.skip_k_cache_insert, self.use_fp4_cache,
            gate_score, compress_ape, index_kpool, positions, self.tail_cache.kv_cache,
            self.tail_cache.prefix, self.topk_backend,
        )
