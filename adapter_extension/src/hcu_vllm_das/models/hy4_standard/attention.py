# SPDX-License-Identifier: Apache-2.0
"""Owned v0.36 MLA construction; native forward bodies remain intact."""

from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

import ast
import hashlib
import inspect
import os
import textwrap
from functools import lru_cache

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym
from vllm.models.hy_v4.nvidia import attention as native

from ...hy4_constructor import bind_constructor
from ...hy4_d576_backend import make_attention
from ..hy_v4_flash.dfly_rotary import HYV4StandardRotaryEmbedding

logger = init_logger("vllm.hy4.gated_output")


@lru_cache
def _gate_stream(device):
    stream = torch.cuda.Stream(device=device, priority=-1)
    logger.info_once("HY4 attention gate stream priority %s", stream.priority)
    return stream


def raw_constructor(function):
    while function.__module__ == "vllm.compilation.decorators":
        if "old_init" not in function.__code__.co_freevars:
            raise RuntimeError("HY4 stock compile constructor anchor changed")
        position = function.__code__.co_freevars.index("old_init")
        function = function.__closure__[position].cell_contents
    return function


def verify_stock_anchor(function, digest):
    body = ast.parse(textwrap.dedent(inspect.getsource(raw_constructor(function))))
    actual = hashlib.sha256(
        ast.dump(body.body[0], include_attributes=False).encode()
    ).hexdigest()
    if actual != digest:
        raise RuntimeError(
            f"HY4 reviewed stock Core source changed: {function.__qualname__}"
        )


def bind_stock_constructor(function, digest, substitutions):
    verify_stock_anchor(function, digest)
    return bind_constructor(function, substitutions)


_STOCK_GET_ROPE = native.get_rope
_STOCK_SKIP = native.compute_skip_topk_layers
_STOCK_INDEXER = native.Indexer
_STOCK_ATTENTION = native.HYV4MLAAttention
_STOCK_INIT = _STOCK_ATTENTION.__init__
_STOCK_INDEX_FORWARD = _STOCK_INDEXER.forward
_STOCK_FORWARD = _STOCK_ATTENTION.forward
_STOCK_INDEX_ATTN = _STOCK_ATTENTION._indexer_and_attn
_INIT_DIGEST = "fce55430fa3aae8f784befea7602e522a14bd19b26c645e5386a9e140577926c"
_FORWARD_DIGEST = "d0f04c47c59d053c2c597159adb9ff81fc37f3b7d88a3329d138eb2ca4ee7765"
_INDEX_DIGEST = "6a7fc73e00814b378de2a404aef423fcba9bfdd1ee8e0c58286cca38eea0345e"


def check_stock_attention_anchors():
    if (
        native.HYV4MLAAttention is not _STOCK_ATTENTION
        or _STOCK_ATTENTION.__init__ is not _STOCK_INIT
        or _STOCK_ATTENTION.forward is not _STOCK_FORWARD
        or _STOCK_ATTENTION._indexer_and_attn is not _STOCK_INDEX_ATTN
        or native.Indexer is not _STOCK_INDEXER
        or _STOCK_INDEXER.forward is not _STOCK_INDEX_FORWARD
        or _STOCK_INIT.__globals__["Indexer"] is not _STOCK_INDEXER
        or _STOCK_INIT.__globals__["get_rope"] is not _STOCK_GET_ROPE
        or _STOCK_INIT.__globals__["compute_skip_topk_layers"] is not _STOCK_SKIP
    ):
        raise RuntimeError("HY4 stock attention code/global owner changed")


def standard_rope(*args, **kwargs):
    return HYV4StandardRotaryEmbedding(_STOCK_GET_ROPE(*args, **kwargs))


def standard_skip_topk(config):
    if getattr(config, "dfly_external_topk", False):
        # Every draft layer is a backbone layer (not an MTP layer); stock
        # construction therefore never creates an indexer or its KV cache.
        return set(range(config.num_hidden_layers))
    return _STOCK_SKIP(config)


def _snapshot_indexer_constructor():
    import os
    from hcu_adapter.infra.kill_switch import op_disabled
    from ...environment import custom_ops_enabled

    mode = os.environ.get('VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP', '0')
    if mode not in ('0', '1'):
        raise ValueError('VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP must be 0 or 1')
    native_init = _STOCK_INDEXER.__init__
    if (mode == '0' or not custom_ops_enabled()
            or op_disabled('hy4_prefill_workspace')):
        return native_init
    from vllm.config import get_current_vllm_config
    from .pd_policy import DIRECT_MOONCAKE_MODULE, is_standard_vl_target

    cfg = get_current_vllm_config()
    model, p = cfg.model_config, cfg.parallel_config
    transfer = cfg.kv_transfer_config
    mm = model.multimodal_config
    if (
        not is_standard_vl_target(model.hf_config)
        or getattr(cfg.speculative_config, "method", None) != "dfly"
        or not uses_gpu_model_runner(cfg) or model.enforce_eager is not True
        or str(model.dtype) != 'torch.bfloat16' or cfg.compilation_config.mode != 0
        or mm is None or any(mm.get_limit_per_prompt(kind) != 0
                            for kind in ('image', 'video'))
        or (transfer is not None and (
            transfer.kv_role != 'kv_producer'
            or transfer.kv_connector != 'MooncakeConnector'
            or transfer.kv_connector_module_path != DIRECT_MOONCAKE_MODULE
        ))
        or (p.tensor_parallel_size, p.pipeline_parallel_size,
            p.prefill_context_parallel_size, p.decode_context_parallel_size,
            p.data_parallel_size) != (1, 1, 16, 1, 1)
        or not p.enable_expert_parallel or p.all2all_backend != 'deepep_high_throughput'
        or any(getattr(p, name, False) for name in (
            'enable_dbo', 'enable_eplb', 'enable_elastic_ep', 'use_ubatching'))
        or cfg.scheduler_config.async_scheduling or cfg.lora_config is not None
        or cfg.attention_config.hisparse_config is not None
        or cfg.cache_config.cache_dtype not in ('auto', 'bfloat16')
    ):
        return native_init
    from ...hy4_indexer_backend import HcuHY4WorkspaceIndexer
    # The indexer's K cache is independently FP8; MLA's BF16 cache is untouched.
    # Reuse the private native constructor/cache binding and metadata builder.
    return HcuHY4WorkspaceIndexer.__init__


class HYV4SnapshotIndexer(_STOCK_INDEXER):
    def __init__(self, *args, **kwargs):
        _snapshot_indexer_constructor()(self, *args, **kwargs)
        self.topk_snapshot = None

    def _prepare_fp8_inputs(self, hidden_states, qr, positions, rotary_emb):
        if (hidden_states.ndim != 2 or hidden_states.shape[0] == 0
                or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda):
            return super().prepare_inputs(hidden_states, qr, positions, rotary_emb)
        from .indexer_fp8_query import pack_query

        query, _ = self.wq_b(qr)
        q_nope, q_pe = query.view(-1, 32, 128).split(64, dim=-1)
        key_weights, _ = self.wk_weights_proj(hidden_states)
        k_nope, k_pe = self.k_norm(key_weights[:, :128]).split(64, dim=-1)
        q_pe, k_pe = rotary_emb(positions, q_pe, k_pe.unsqueeze(1))
        q_fp8, weights = pack_query(q_nope, q_pe, key_weights[:, 128:], self.softmax_scale)
        key = torch.cat((k_nope, k_pe.squeeze(1)), dim=-1)
        logger.info_once("HY4 fused Indexer FP8 query and weight preparation active")
        return hidden_states, q_fp8, key, weights

    def forward(self, hidden_states, qr, positions, rotary_emb):
        result = super().forward(hidden_states, qr, positions, rotary_emb)
        if self.topk_snapshot is not None:
            rows = hidden_states.shape[0]
            if self.topk_indices_buffer is None:
                raise RuntimeError("HY4 producer snapshot has no logical top-k buffer")
            self.topk_snapshot[:rows].copy_(self.topk_indices_buffer[:rows])
        return result


verify_stock_anchor(
    _STOCK_INDEX_ATTN,
    "1fb1ab33dacd285b77f765eca4d1c0cbee38ddc339778a304d576c12e4a3a09b",
)
verify_stock_anchor(_STOCK_FORWARD, _FORWARD_DIGEST)
verify_stock_anchor(_STOCK_INDEX_FORWARD, _INDEX_DIGEST)
_BOUND_INIT = bind_stock_constructor(
    _STOCK_INIT,
    _INIT_DIGEST,
    {
        "get_rope": standard_rope,
        "Indexer": HYV4SnapshotIndexer,
        "compute_skip_topk_layers": standard_skip_topk,
        "MLAAttention": make_attention,
    },
)


class HYV4StandardAttention(_STOCK_ATTENTION):
    def __init__(self, *args, **kwargs):
        check_stock_attention_anchors()
        config = kwargs.get("config", args[1] if len(args) > 1 else None)
        if config is None:
            raise ValueError("Standard HY4 attention requires its real config")
        self.external_topk = bool(getattr(config, "dfly_external_topk", False))
        if self.external_topk:
            layer = kwargs.get("layer_idx", 0)
            prefix = kwargs.get("prefix", "")
            if (
                not 0 <= layer < config.num_hidden_layers
                or int(prefix.split(".")[-2]) != layer
            ):
                raise ValueError(
                    "External-topk draft must use a valid backbone layer id"
                )
        _BOUND_INIT(self, *args, **kwargs)
        self._topk_snapshot = None
        if self.external_topk and (self.indexer is not None or self.create_indexer):
            raise RuntimeError("External-topk draft registered an unused indexer")
        self.post_proj_norm = (
            RMSNorm(self.hidden_size, config.rms_norm_eps)
            if getattr(config, "attn_post_proj_norm", False)
            else None
        )
        self._gated_quant_forward = None
        self._shared_query_int8 = None
        self._shared_int8_pending = False
        self._shared_gate_int8 = None
        self._pending_gate = None
        self._gate_overlap = False
        self._reuse_mla_output = False
        if (os.getenv("HCU_VLLM_HY4_GATED_OUTPUT_QUANT") == "1"
                and self.gated_mla and not self.use_hpc_gated_mla
                and self.linear_gate is not None and self.linear_gate.bias is None
                and config.gating_type == "elementwise"):
            from vllm.config import get_current_vllm_config
            from ...hy4_dense_fusion import enabled

            cfg = get_current_vllm_config()
            p = cfg.parallel_config
            if (enabled(cfg) and cfg.kv_transfer_config is None
                    and cfg.model_config.enforce_eager
                    and not cfg.scheduler_config.async_scheduling
                    and (p.tensor_parallel_size, p.pipeline_parallel_size,
                         p.prefill_context_parallel_size, p.decode_context_parallel_size,
                         p.data_parallel_size) == (1, 1, 16, 1, 1)):
                self._gated_quant_forward = bind_constructor(
                    _STOCK_FORWARD, {"hpc_gated_mla_gemm": self._quantize_gated_output})
                self._gate_overlap = os.getenv("HCU_VLLM_HY4_GATE_OVERLAP") == "1"
                self._reuse_mla_output = (not self.external_topk
                    and os.getenv("HCU_VLLM_HY4_REUSE_MLA_OUTPUT") == "1")
                if self._gate_overlap or self._reuse_mla_output:
                    self._indexer_and_attn = self._indexer_and_attn_with_gate
                if not self.external_topk and os.getenv("HCU_VLLM_HY4_STRIDED_MROPE") == "1":
                    from .strided_mrope import StridedMRotaryEmbedding

                    self.rotary_emb = StridedMRotaryEmbedding(self.rotary_emb.rotary)
                    if self.indexer_rope_emb is not None:
                        self.indexer_rope_emb = StridedMRotaryEmbedding(self.indexer_rope_emb.rotary)
                self._shared_int8_pending = (
                    not self.external_topk
                    and os.getenv("HCU_VLLM_HY4_SHARE_QUERY_INT8") == "1"
                )

                indexer = self.indexer
                if (not self.external_topk and indexer is not None
                        and os.getenv("HCU_VLLM_HY4_FUSED_INDEXER_FP8") == "1"
                        and (indexer.n_head, indexer.head_dim, indexer.rope_dim,
                             indexer.quant_block_size, indexer.scale_fmt) == (32, 128, 64, 128, "ue8m0")):
                    indexer.prepare_inputs = indexer._prepare_fp8_inputs

    def _init_shared_int8(self):
        from .shared_query_int8 import SharedQueryInt8

        if (self.is_sparse and not self.skip_topk and self.indexer is not None
                and self.q_b_proj is not None
                and SharedQueryInt8.supports(self.q_b_proj, self.indexer.wq_b)):
            self._shared_query_int8 = SharedQueryInt8(
                self.q_b_proj, self.indexer.wq_b, 2048, "Indexer query")
        if (self.fused_qkv_a_proj is not None and self.linear_gate is not None
                and SharedQueryInt8.supports(self.fused_qkv_a_proj, self.linear_gate)):
            self._shared_gate_int8 = SharedQueryInt8(
                self.fused_qkv_a_proj, self.linear_gate, 6144, "gate")
        self._shared_int8_pending = False

    def _indexer_and_attn_with_gate(self, hidden_states, q_c, positions, q, kv_c_normed, k_pe, out):
        if self._gate_overlap and self.use_hpc_gated_mla and hidden_states.shape[0] >= 1024:
            stream = _gate_stream(hidden_states.device)
            stream.wait_stream(torch.cuda.current_stream(hidden_states.device))
            with torch.cuda.stream(stream):
                hidden_states.record_stream(stream)
                self._pending_gate = self.linear_gate(hidden_states)[0]
            logger.info_once("HY4 attention gate projection on auxiliary stream active")
        if not self._reuse_mla_output or not self.use_hpc_gated_mla:
            return super()._indexer_and_attn(hidden_states, q_c, positions, q, kv_c_normed, k_pe, out)
        if self.indexer is not None and self.is_sparse and not self.skip_topk:
            self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)
        if self.is_sparse:
            self.mla_attn.impl.record_logical_topk_ready()
        result = self.mla_attn(q, kv_c_normed, k_pe, output_shape=out.shape)
        if result.shape == out.shape and result.dtype == out.dtype and result.device == out.device:
            out.set_(result)
            logger.info_once("HY4 reuses attention output storage before gating")
        else:
            out.copy_(result)

    def _quantize_gated_output(self, hidden_states, _weight, attention):
        from .gated_output import quantize_gated_output

        gate = self._pending_gate
        if gate is None:
            gate = self.linear_gate(hidden_states)[0]
        else:
            stream = torch.cuda.current_stream(hidden_states.device)
            stream.wait_stream(_gate_stream(hidden_states.device))
            gate.record_stream(stream)
        quantized = quantize_gated_output(attention, gate)
        if quantized is None:
            return attention * gate.sigmoid()
        logger.info_once("HY4 fused attention output gating and token INT8 quantization active")
        return quantized

    @property
    def topk_snapshot(self):
        return self._topk_snapshot

    @topk_snapshot.setter
    def topk_snapshot(self, value):
        self._topk_snapshot = value
        if self.indexer is not None:
            self.indexer.topk_snapshot = value

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        if self._shared_int8_pending:
            self._init_shared_int8()
        if self._shared_query_int8 is not None:
            self._shared_query_int8.cached = None
        if self._shared_gate_int8 is not None:
            self._shared_gate_int8.cached = None
        if (self._gated_quant_forward is not None and hidden_states.is_contiguous()
                and get_input_quant_key(self.o_proj) == kInt8DynamicTokenSym):
            self.use_hpc_gated_mla = True
            try:
                output = self._gated_quant_forward(self, positions, hidden_states, llama_4_scaling)
            finally:
                self.use_hpc_gated_mla = False
                self._pending_gate = None
                if self._shared_query_int8 is not None:
                    self._shared_query_int8.cached = None
                if self._shared_gate_int8 is not None:
                    self._shared_gate_int8.cached = None
        else:
            output = super().forward(positions, hidden_states, llama_4_scaling)
        return (
            self.post_proj_norm(output) if self.post_proj_norm is not None else output
        )
