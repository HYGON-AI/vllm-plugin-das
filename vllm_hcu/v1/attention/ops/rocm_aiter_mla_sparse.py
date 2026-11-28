# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
import functools
import importlib
import math
from importlib.util import find_spec
from inspect import Parameter, signature

import torch
import torch.nn.functional as F

from vllm import envs
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import LayerNameType
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton

if current_platform.is_rocm():
    from vllm.platforms.rocm import _ON_GFX942
else:
    _ON_GFX942 = False
    
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerPrefillMetadata
import vllm_hcu.platforms.envs as henvs 
from vllm_hcu.platforms.hcu import on_gfx938
from vllm_hcu.v1.attention.ops.decode_topk import get_decode_topk_output_buffer

from vllm_hcu.v1.attention.ops.fp8_paged_mqa_gfx938 import (
    gfx938_fp8_paged_mqa_logits,
)

lightop_attention = None
aiter_paged_mqa_logits_fn = None
deepgemm_paged_mqa_logits_fn = None
logger = init_logger(__name__)


def _get_lightop_attention():
    global lightop_attention
    if lightop_attention is None:
        from lightop import attention

        lightop_attention = attention
    return lightop_attention


sparse_mask_paged_mqa_logits_fn = None


def _get_deepgemm_paged_mqa_logits():
    """Lazily resolve deepgemm's paged-MQA scorer (block-padded pages OK)."""
    global deepgemm_paged_mqa_logits_fn
    if deepgemm_paged_mqa_logits_fn is None:
        try:
            from deepgemm import paged_mqa_logits as deepgemm_pml

            deepgemm_paged_mqa_logits_fn = deepgemm_pml
        except ImportError:
            return None
    return deepgemm_paged_mqa_logits_fn


def _get_aiter_paged_mqa_logits():
    """Lazily resolve aiter's token-major paged-MQA scorer (gfx938)."""
    global aiter_paged_mqa_logits_fn
    if aiter_paged_mqa_logits_fn is None:
        try:
            from aiter import paged_mqa_logits

            aiter_paged_mqa_logits_fn = paged_mqa_logits
        except ImportError:
            return None
    return aiter_paged_mqa_logits_fn


_GLOBAL_LOGITS_BUFFERS = {}

# mqa_logits分块全局缓存大小，避免大输入打开pc时OOM
MAX_ELEMENTS = 16384 * 16384


def get_logits_buffer(device):
    global _GLOBAL_LOGITS_BUFFERS

    if device not in _GLOBAL_LOGITS_BUFFERS or _GLOBAL_LOGITS_BUFFERS[device].numel() < MAX_ELEMENTS:
        _GLOBAL_LOGITS_BUFFERS[device] = torch.empty(
            MAX_ELEMENTS,
            dtype=torch.float32,
            device=device
        )
    return _GLOBAL_LOGITS_BUFFERS[device]


def mqa_logits_inner_chunked(
        chunk: DeepseekV32IndexerPrefillMetadata,
        q_fp8: torch.Tensor,
        k_fp8: torch.Tensor,
        weights: torch.Tensor,
        k_scale: torch.Tensor,
        topk_indices_buffer: torch.Tensor,
        topk_tokens: int):
    """
    Chunked Impl of mqa_logits for avoiding oom When prefix cache is heavily hit.
    """
    q_all = q_fp8[chunk.token_start:chunk.token_end]
    weights_all = weights[chunk.token_start:chunk.token_end]
    ks_all = chunk.cu_seqlen_ks
    ke_all = chunk.cu_seqlen_ke
    
    num_q = q_all.shape[0]
    num_k = k_fp8.shape[0]

    is_q_fp16_bf16 = q_all.dtype in (torch.float16, torch.bfloat16)
    align_size = 128 if is_q_fp16_bf16 else 1
    
    kv_seq_len_aligned = (num_k + align_size - 1) // align_size * align_size

    logits_buffer = get_logits_buffer(q_fp8.device)
    current_capacity = logits_buffer.numel()
    max_q_chunk_num = current_capacity // max(1, kv_seq_len_aligned)
    if align_size > 1:
        max_q_chunk_num = (max_q_chunk_num // align_size) * align_size
    max_q_chunk_num = max(1, max_q_chunk_num)

    slices = []

    for start_idx in range(0, num_q, max_q_chunk_num):
        end_idx = min(start_idx + max_q_chunk_num, num_q)
        slices.append((start_idx, end_idx))

    for q_start, q_end in slices:
        if q_end <= q_start:
            continue
            
        q_slice = q_all[q_start:q_end]
        weights_slice = weights_all[q_start:q_end]

        ks_slice = ks_all[q_start:q_end]
        ke_slice = ke_all[q_start:q_end]

        q_len = q_end - q_start
        q_seq_len_aligned = (q_len + align_size - 1) // align_size * align_size

        required_size = q_seq_len_aligned * kv_seq_len_aligned
        logits_slice_view = logits_buffer[:required_size].view(q_seq_len_aligned, kv_seq_len_aligned)

        chunk_k_scale = k_scale.view(torch.float32).flatten() if on_gfx938() else None

        _get_lightop_attention().mqa_logits(
            q_slice,  
            k_fp8, 
            weights_slice.float().contiguous(),
            ks_slice, 
            ke_slice,
            chunk_k_scale,
            True,
            logits_slice_view # padded properly out of box for hardware requirements
        )

        # Extract the exact logical valid window for downstream topk
        logits_slice = logits_slice_view[:q_len, :num_k]

        num_rows_slice = logits_slice.shape[0]
                
        topk_indices_slice = topk_indices_buffer[
            chunk.token_start + q_start : chunk.token_start + q_end, :topk_tokens
        ]
        
        top_k_per_row_prefill_impl = _get_lightop_attention().top_k_per_row_prefill if \
            henvs.VLLM_HCU_USE_LIGHTOP_TOPK and \
            henvs.VLLM_HCU_USE_CUSTOM_OPS \
            else torch.ops._C.top_k_per_row_prefill
        
        top_k_per_row_prefill_impl(
            logits_slice,
            ks_slice,
            ke_slice,
            topk_indices_slice,
            num_rows_slice,
            logits_slice.stride(0), # Automatically fetches kv_seq_len_aligned stride
            logits_slice.stride(1),
            topk_tokens,)


@triton.jit
def _indexer_k_quant_and_cache_kernel(
    k_ptr,  # [num_tokens, head_dim]
    kv_cache_ptr,  # [n_blks, blk_size//tile_block, head_dim // 16B, tile_block, 16B]
    # [n_blocks, blk_size, head_dim]
    kv_cache_scale_ptr,  # [n_blks, blk_size]
    slot_mapping_ptr,  # [num_tokens]
    kv_cache_scale_stride,
    kv_cache_value_stride,
    block_size,
    num_tokens,
    head_dim: tl.constexpr,
    LAYOUT: tl.constexpr,
    BLOCK_TILE_SIZE: tl.constexpr,
    HEAD_TILE_SIZE: tl.constexpr,
    IS_FNUZ: tl.constexpr,
    USE_UE8M0: tl.constexpr,
):
    tid = tl.program_id(0)
    offset = tl.arange(0, head_dim)
    if LAYOUT == "SHUFFLE":
        tile_offset = (
            offset // HEAD_TILE_SIZE * BLOCK_TILE_SIZE * HEAD_TILE_SIZE
            + offset % HEAD_TILE_SIZE
        )
    else:
        tile_offset = offset
    tile_store_offset = tile_offset
    # for idx in tl.range(tid, num_tokens, n_program):
    src_ptr = k_ptr + tid * head_dim
    slot_id = tl.load(slot_mapping_ptr + tid)
    if slot_id < 0:
        return
    block_id = slot_id // block_size
    block_offset = slot_id % block_size
    tile_block_id = block_offset // BLOCK_TILE_SIZE
    tile_block_offset = block_offset % BLOCK_TILE_SIZE
    val = tl.load(src_ptr + offset)
    amax = tl.max(val.abs(), axis=-1).to(tl.float32)
    if IS_FNUZ:
        scale = tl.maximum(1e-4, amax) / 224.0
    else:
        scale = tl.maximum(1e-4, amax) / 448.0

    if USE_UE8M0:
        scale = tl.exp2(tl.ceil(tl.log2(scale)))

    fp8_val = (val.to(tl.float32) / scale).to(kv_cache_ptr.type.element_ty)
    if LAYOUT == "SHUFFLE":
        dst_ptr = (
            kv_cache_ptr
            + block_id * kv_cache_value_stride
            + tile_block_id * BLOCK_TILE_SIZE * head_dim
            + tile_block_offset * HEAD_TILE_SIZE
        )
    else:
        dst_ptr = (
            kv_cache_ptr + block_id * kv_cache_value_stride + block_offset * head_dim
        )
    tl.store(dst_ptr + tile_store_offset, fp8_val)
    dst_scale_ptr = kv_cache_scale_ptr + block_id * kv_cache_scale_stride + block_offset
    tl.store(dst_scale_ptr, scale)


def indexer_k_quant_and_cache_triton(
    k: torch.Tensor,
    kv_cache: torch.Tensor,  # [num_blocks, block_size, head_dim + 4]
    slot_mapping: torch.Tensor,
    quant_block_size,
    scale_fmt,
    block_tile_size=16,
    head_tile_size=16,
    layout: str = "SHUFFLE",
):
    num_blocks = kv_cache.shape[0]
    head_dim = k.shape[-1]
    num_tokens = slot_mapping.shape[0]
    block_size = kv_cache.shape[1]
    # In real layout, we store the first portion as kv cache value
    # and second portion as kv cache scale
    kv_cache = kv_cache.view(num_blocks, -1)
    fp8_dtype = current_platform.fp8_dtype()
    kv_cache_value = kv_cache[:, : block_size * head_dim].view(fp8_dtype)
    kv_cache_scale = kv_cache[:, block_size * head_dim :].view(torch.float32)
    head_tile_size = head_tile_size // kv_cache.element_size()
    grid = (num_tokens,)
    _indexer_k_quant_and_cache_kernel[grid](
        k,
        kv_cache_value,
        kv_cache_scale,
        slot_mapping,
        kv_cache_scale.stride(0),
        kv_cache_value.stride(0),
        block_size,
        num_tokens,
        head_dim,
        layout,
        block_tile_size,
        head_tile_size,
        IS_FNUZ=current_platform.fp8_dtype() == torch.float8_e4m3fnuz,
        USE_UE8M0=scale_fmt == "ue8m0",
    )


@triton.jit
def _cp_gather_indexer_quant_cache_kernel(
    kv_cache_ptr,  # [n_blks,blk_size//tile_blk,head_dim//16B,tile_blk,16B]
    # [n_blks, blk_size, head_dim]
    kv_cache_scale_ptr,  # [n_blks, blk_size]
    k_fp8_ptr,  # [num_tokens, head_dim]
    k_scale_ptr,  # [num_tokens]
    block_table_ptr,  # [batch_size, block_table_stride]
    cu_seqlen_ptr,  # [batch_size + 1]
    token_to_seq_ptr,  # [num_tokens]
    block_size,
    block_table_stride,
    kv_cache_stride,
    kv_cache_scale_stride,
    LAYOUT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_TILE_SIZE: tl.constexpr,
    HEAD_TILE_SIZE: tl.constexpr,
):
    tid = tl.program_id(0)
    offset = tl.arange(0, HEAD_DIM)
    batch_id = tl.load(token_to_seq_ptr + tid)
    batch_start = tl.load(cu_seqlen_ptr + batch_id)
    batch_end = tl.load(cu_seqlen_ptr + batch_id + 1)
    batch_offset = tid - batch_start
    if tid >= batch_end:
        return
    block_table_id = batch_offset // block_size
    block_offset = batch_offset % block_size
    block_table_offset = batch_id * block_table_stride + block_table_id
    block_id = tl.load(block_table_ptr + block_table_offset)
    tiled_block_id = block_offset // BLOCK_TILE_SIZE
    tiled_block_offset = block_offset % BLOCK_TILE_SIZE
    if LAYOUT == "SHUFFLE":
        src_cache_offset = (
            block_id * kv_cache_stride
            + tiled_block_id * HEAD_DIM * BLOCK_TILE_SIZE
            + tiled_block_offset * HEAD_TILE_SIZE
        )
    else:
        src_cache_offset = block_id * kv_cache_stride + block_offset * HEAD_DIM
    src_scale_offset = block_id * kv_cache_scale_stride + block_offset
    dst_offset = tid * HEAD_DIM
    src_scale_ptr = kv_cache_scale_ptr + src_scale_offset
    src_cache_ptr = kv_cache_ptr + src_cache_offset
    dst_k_ptr = k_fp8_ptr + dst_offset
    scale_val = tl.load(src_scale_ptr)
    tl.store(k_scale_ptr + tid, scale_val)
    if LAYOUT == "SHUFFLE":
        tiled_src_offset = (
            offset // HEAD_TILE_SIZE * HEAD_TILE_SIZE * BLOCK_TILE_SIZE
            + offset % HEAD_TILE_SIZE
        )
    else:
        tiled_src_offset = offset
    val = tl.load(src_cache_ptr + tiled_src_offset)
    tl.store(dst_k_ptr + offset, val)


def cp_gather_indexer_k_quant_cache_triton(
    k_cache: torch.Tensor,  # [num_blocks, block_size, head_dim + 4]
    k_fp8: torch.Tensor,
    k_fp8_scale: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlen: torch.Tensor,
    token_to_seq: torch.Tensor,
    block_tile_size: int = 16,
    head_tile_size: int = 16,
    layout: str = "SHUFFLE",
):
    num_tokens = k_fp8.size(0)
    block_size = k_cache.size(1)
    block_table_stride = block_table.stride(0)
    head_dim = k_fp8.shape[-1]
    num_blocks = k_cache.shape[0]
    # we assume the kv cache already been split to 2 portion
    k_cache = k_cache.view(num_blocks, -1)
    fp8_dtype = current_platform.fp8_dtype()
    k_cache_value = k_cache[:, : block_size * head_dim].view(fp8_dtype)
    k_cache_scale = k_cache[:, block_size * head_dim :].view(torch.float32)
    grid = (num_tokens,)
    k_fp8_scale = k_fp8_scale.view(torch.float32)
    _cp_gather_indexer_quant_cache_kernel[grid](
        k_cache_value,
        k_cache_scale,
        k_fp8,
        k_fp8_scale,
        block_table,
        cu_seqlen,
        token_to_seq,
        block_size,
        block_table_stride,
        k_cache_value.stride(0),
        k_cache_scale.stride(0),
        layout,
        head_dim,
        block_tile_size,
        head_tile_size,
    )


@triton.jit
def _indexer_k_bf16_cache_kernel(
    k_ptr,  # [num_tokens, head_dim] (bf16)
    kv_cache_ptr,  # [n_blks, block_size, head_dim] (bf16)
    slot_mapping_ptr,  # [num_tokens]
    kv_cache_stride,  # KV Cache 第一维的stride
    block_size: tl.constexpr,
    num_tokens: tl.constexpr,
    head_dim: tl.constexpr,
    LAYOUT: tl.constexpr,
    BLOCK_TILE_SIZE: tl.constexpr,
    HEAD_TILE_SIZE: tl.constexpr,
):
    """
    Triton 核函数：将 BF16 类型的 K 张量写入 KV Cache（
    """
    tid = tl.program_id(0)
    
    # 边界检查：超出 token 范围直接返回
    if tid >= num_tokens:
        return
    
    # 定义头维度索引偏移（覆盖整个 head_dim）
    offset = tl.arange(0, head_dim)
    
    # 计算输入 K 张量的源指针偏移
    src_ptr = k_ptr + tid * head_dim
    
    # 加载当前 token 对应的 cache slot ID
    slot_id = tl.load(slot_mapping_ptr + tid)
    
    # 无效 slot（-1）直接返回
    if slot_id < 0:
        return
    
    # 计算 block ID 和块内偏移
    block_id = slot_id // block_size
    block_offset = slot_id % block_size
    
    # 分块相关的偏移计算（兼容 SHUFFLE 布局）
    tile_block_id = block_offset // BLOCK_TILE_SIZE
    tile_block_offset = block_offset % BLOCK_TILE_SIZE
    
    # 根据布局计算 KV Cache 的目标指针偏移
    if LAYOUT == "SHUFFLE":
        # SHUFFLE 布局的偏移计算
        tile_offset = (
            offset // HEAD_TILE_SIZE * BLOCK_TILE_SIZE * HEAD_TILE_SIZE
            + offset % HEAD_TILE_SIZE
        )
        dst_ptr = (
            kv_cache_ptr
            + block_id * kv_cache_stride
            + tile_block_id * BLOCK_TILE_SIZE * head_dim
            + tile_block_offset * HEAD_TILE_SIZE
        )
    else:
        # NHD 标准布局
        tile_offset = offset
        dst_ptr = (
            kv_cache_ptr + block_id * kv_cache_stride + block_offset * head_dim
        )
    
    val = tl.load(src_ptr + offset)
    
    tl.store(dst_ptr + tile_offset, val)

def _indexer_bf16_cache_as_page_view(
    kv_cache: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    """Return the single-head indexer cache as ``[blocks, tokens, dim]``.

    vLLM can bind a per-layer MLA cache in either LBHNC or LBNHC order, so the
    singleton head axis can be dimension 1 or 2.  The BF16 writer operates on
    physical pages and must not assume one global KV-cache layout.
    """
    if kv_cache.ndim == 4:
        if kv_cache.shape[-1] != head_dim:
            raise ValueError(
                "Indexer BF16 cache head_dim mismatch: "
                f"expected {head_dim}, got {kv_cache.shape[-1]}"
            )
        if kv_cache.shape[1] == 1:
            kv_cache = kv_cache.squeeze(1)
        elif kv_cache.shape[2] == 1:
            kv_cache = kv_cache.squeeze(2)
        else:
            raise ValueError(
                "Indexer BF16 cache must use a single-head LBHNC or LBNHC "
                f"layout, got shape {tuple(kv_cache.shape)}"
            )

    kv_cache = _indexer_cache_as_hipc_view(kv_cache)
    if kv_cache.ndim != 3 or kv_cache.shape[2] != head_dim:
        raise ValueError(
            "Indexer BF16 cache must resolve to [blocks, tokens, head_dim], "
            f"got shape {tuple(kv_cache.shape)} for head_dim={head_dim}"
        )
    return kv_cache


def indexer_k_bf16_cache_triton(
    k: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_tile_size=16,
    head_tile_size=16,
):
    """
    将 BF16 类型的 K 张量写入 BF16 类型的 KV Cache
    Args:
        k: 输入 K 张量 [num_tokens, head_dim] (bf16)
        kv_cache: KV Cache 张量 [num_blocks, block_size, head_dim] 或 vLLM
            逻辑视图 [num_blocks, 1, block_size, head_dim] (bf16)
        slot_mapping: token 到 cache slot 的映射 [num_tokens]
        block_tile_size: 块分块大小
        head_tile_size: 头维度分块大小
    """
    kv_cache = _indexer_bf16_cache_as_page_view(kv_cache, k.shape[-1])

    # 输入类型校验
    assert k.dtype == torch.bfloat16, "k 必须是 bf16 类型"
    assert kv_cache.dtype == torch.bfloat16, "kv_cache 必须是 bf16 类型"
    
    head_dim = k.shape[-1]
    num_tokens = slot_mapping.shape[0]

    kv_cache = _indexer_cache_as_bf16_nhd_view(kv_cache, head_dim)
    num_blocks = kv_cache.shape[0]
    block_size = kv_cache.shape[1]
    
    # 重塑 KV Cache 为二维（便于指针计算）
    kv_cache_2d = kv_cache.view(num_blocks, -1)  # [num_blocks, block_size * head_dim]
    
    # 调整 head_tile_size（兼容原逻辑，按字节数归一化）
    head_tile_size = head_tile_size // kv_cache.element_size()
    
    # 配置 Triton 核函数的 grid（每个 token 一个 program）
    grid = (num_tokens,)
    

    _indexer_k_bf16_cache_kernel[grid](
        k,
        kv_cache_2d,
        slot_mapping,
        kv_cache_2d.stride(0), 
        block_size,
        num_tokens,
        head_dim,
        "NHD",  # 布局类型
        block_tile_size,
        head_tile_size,
    )

@triton.jit
def _cp_gather_indexer_k_bf16_cache_kernel(
    kv_cache_ptr,  # [num_blocks, block_size * head_dim] (bf16)
    k_bf16_ptr,    # [num_tokens, head_dim] (bf16)
    block_table_ptr,
    cu_seq_lens_ptr,
    block_size: tl.constexpr,
    batch_size: tl.constexpr,
    num_blocks_per_seq: tl.constexpr,
    kv_cache_stride: tl.constexpr,
    head_dim: tl.constexpr,
    num_tokens: tl.constexpr,
    BLOCK_TILE_SIZE: tl.constexpr,
    HEAD_TILE_SIZE: tl.constexpr,
):
    """
    Triton 核函数 BF16 K Cache 收集
    """
    token_idx = tl.program_id(0)
    
    # 边界检查：超出 token 范围直接返回
    if token_idx >= num_tokens:
        return
    
    # 定义头维度索引偏移（覆盖整个 head_dim）
    head_offset = tl.arange(0, head_dim)
    
    batch_idx = tl.full((), -1, dtype=tl.int32)
    
    # 遍历所有 batch（Triton 支持有限循环，需固定循环次数）
    for b in tl.static_range(batch_size):
        # 加载当前 batch 的序列起始/结束位置
        seq_start = tl.load(cu_seq_lens_ptr + b)
        seq_end = tl.load(cu_seq_lens_ptr + b + 1)
        
        # 条件判断：当前 token 是否属于该 batch
        is_in_batch = (token_idx >= seq_start) & (token_idx < seq_end)
        # 条件赋值：如果属于该 batch，更新 batch_idx（替代 break）
        batch_idx = tl.where(is_in_batch, b, batch_idx)
    
    # 无效的 batch ID（token 不在任何序列中），直接返回
    if batch_idx == -1:
        return
    
    # --------------------------
    # 计算序列内偏移和 block 索引
    # --------------------------
    # token 在所属序列内的相对偏移
    seq_start = tl.load(cu_seq_lens_ptr + batch_idx)
    inbatch_seq_idx = token_idx - seq_start
    
    # 计算该 token 对应的 block 索引（block_table 中的位置）
    block_table_id = inbatch_seq_idx // block_size
    
    # 边界检查：block 索引超出范围则返回
    if block_table_id >= num_blocks_per_seq:
        return
    
    # 计算 block_table 中的内存偏移并加载 block ID
    block_table_offset = batch_idx * num_blocks_per_seq + block_table_id
    block_id = tl.load(block_table_ptr + block_table_offset)
    
    # 计算 token 在 block 内的偏移
    block_offset = inbatch_seq_idx % block_size
    
    # --------------------------
    # 计算内存偏移
    # --------------------------
    # KV Cache 源偏移：block_id * 块步长 + 块内偏移 * head_dim
    src_block_offset = block_id * kv_cache_stride
    src_inblock_offset = src_block_offset + block_offset * head_dim
    
    # 输出张量目标偏移
    dst_inblock_offset = token_idx * head_dim

    src_ptr = kv_cache_ptr + src_inblock_offset + head_offset
    val = tl.load(src_ptr)
    
    dst_ptr = k_bf16_ptr + dst_inblock_offset + head_offset
    tl.store(dst_ptr, val)

def cp_gather_indexer_k_bf16_cache_triton(
    k_cache: torch.Tensor,
    k_bf16: torch.Tensor,   # [num_tokens, head_dim] (bf16)
    block_table: torch.Tensor,  # [batch_size, num_blocks_per_seq]
    cu_seq_lens: torch.Tensor,  # [batch_size + 1]
    block_tile_size: int = 16,
    head_tile_size: int = 16,
):
    """
    BF16 K Cache 收集算子
    Args:
        k_cache: K缓存张量 [num_blocks, block_size, head_dim] 或 vLLM
            逻辑视图 [num_blocks, 1, block_size, head_dim] (bf16)
        k_bf16: 输出张量 [num_tokens, head_dim] (bf16)
        block_table: 块表 [batch_size, num_blocks_per_seq]
        cu_seq_lens: 序列长度累积数组 [batch_size + 1]
        block_tile_size: 块分块大小
        head_tile_size: 头维度分块大小
    """
    # 输入类型校验
    assert k_cache.dtype == torch.bfloat16, "k_cache 必须是 bf16 类型"
    assert k_bf16.dtype == torch.bfloat16, "k_bf16 必须是 bf16 类型"
    
    num_tokens = k_bf16.size(0)
    head_dim = k_bf16.shape[-1]
    k_cache = _indexer_cache_as_bf16_nhd_view(k_cache, head_dim)
    block_size = k_cache.size(1)
    num_blocks = k_cache.shape[0]
    batch_size = block_table.size(0)
    num_blocks_per_seq = block_table.size(1)
    
    # 重塑缓存张量（便于指针计算）
    k_cache_2d = k_cache.view(num_blocks, -1)  # [num_blocks, block_size * head_dim]
    
    # 配置 Triton 核函数的 grid（每个 token 一个 program）
    grid = (num_tokens,)
    
    _cp_gather_indexer_k_bf16_cache_kernel[grid](
        k_cache_2d,
        k_bf16,
        block_table,
        cu_seq_lens,
        block_size,
        batch_size,
        num_blocks_per_seq,
        k_cache_2d.stride(0),  # kv_cache stride (block维度)
        head_dim,
        num_tokens,
        block_tile_size,
        head_tile_size,
    )
    
# Taken from https://github.com/deepseek-ai/DeepGEMM/blob/main/tests/test_attention.py#L156
def fp8_paged_mqa_logits_torch(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
):
    fp8_dtype = current_platform.fp8_dtype()
    batch_size, next_n, heads, dim = q.size()
    block_size = kv_cache.shape[1]
    # Shapes depend only on the capture bucket, never on GPU scalar values.
    # Read complete logical pages, masking unused table entries before gather.
    num_pages = (max_model_len + block_size - 1) // block_size
    if block_tables.shape[1] < num_pages:
        # Metadata may allocate only enough columns for this bucket.
        num_pages = block_tables.shape[1]
    if context_lens.ndim == 1:
        # One final context length per request: each query has its own causal end.
        ends = context_lens[:batch_size, None] - next_n + 1 + torch.arange(next_n, device=q.device)[None, :]
    else:
        # Compressed indexer metadata supplies exact per-query cache lengths.
        ends = context_lens[:batch_size, :next_n]
    logits = torch.full(
        (batch_size, next_n, max_model_len), float("-inf"),
        dtype=torch.float32, device=q.device,
    )
    flat_cache = kv_cache.reshape(-1, block_size * (dim + 4))
    # Bound temporary KV/score storage independently of the context limit.
    # Loop bounds use tensor shapes only, so replay may change lengths/pages.
    # The final logits allocation remains part of the existing top-k ABI.
    for batch_start in range(0, batch_size, 8):
        batch_end = min(batch_start + 8, batch_size)
        batch_count = batch_end - batch_start
        chunk_ends = ends[batch_start:batch_end]
        lengths = chunk_ends.amax(dim=1)
        query = q[batch_start:batch_end].float().reshape(
            batch_count, next_n * heads, dim
        )
        query_weights = weights.reshape(batch_size, next_n, heads, 1)[
            batch_start:batch_end
        ]
        bytes_per_page = batch_count * block_size * (
            dim * 6 + next_n * heads * 4 + next_n * 4 + 8
        )
        pages_per_chunk = max(1, (8 * 1024 * 1024) // bytes_per_page)
        for page_start in range(0, num_pages, pages_per_chunk):
            page_end = min(page_start + pages_per_chunk, num_pages)
            page_count = page_end - page_start
            page_offsets = torch.arange(page_start, page_end, device=q.device)
            valid_pages = page_offsets[None, :] * block_size < lengths[:, None]
            page_ids = torch.where(
                valid_pages,
                block_tables[batch_start:batch_end, page_start:page_end],
                0,
            ).long()
            pages = flat_cache.index_select(0, page_ids.reshape(-1))
            values = pages[:, :block_size * dim].contiguous().view(fp8_dtype)
            values = values.reshape(batch_count, page_count * block_size, dim).float()
            scales = pages[:, block_size * dim:].contiguous().view(torch.float32)
            scales = scales.reshape(batch_count, page_count * block_size)
            scores = torch.bmm(query, values.transpose(1, 2)).reshape(
                batch_count, next_n, heads, page_count * block_size
            )
            scores.relu_().mul_(query_weights)
            scores = scores.sum(dim=2).mul_(scales[:, None, :])
            token_start = page_start * block_size
            token_end = min(page_end * block_size, max_model_len)
            offsets = torch.arange(
                token_start, page_end * block_size, device=q.device
            )
            scores.masked_fill_(
                offsets[None, None, :] >= chunk_ends[:, :, None], float("-inf")
            )
            logits[batch_start:batch_end, :, token_start:token_end].copy_(
                scores[:, :, :token_end - token_start]
            )
    return logits.reshape(batch_size * next_n, max_model_len)


@functools.lru_cache
def paged_mqa_logits_module():
    paged_mqa_logits_module_path = None
    if find_spec("aiter.ops.triton.pa_mqa_logits") is not None:
        paged_mqa_logits_module_path = "aiter.ops.triton.pa_mqa_logits"
    elif find_spec("aiter.ops.triton.attention.pa_mqa_logits") is not None:
        paged_mqa_logits_module_path = "aiter.ops.triton.attention.pa_mqa_logits"

    if paged_mqa_logits_module_path is not None:
        try:
            module = importlib.import_module(paged_mqa_logits_module_path)
            return module
        except ImportError:
            return None
    return None


def _paged_mqa_cache_kernel_view(kv_cache_fp8: torch.Tensor) -> torch.Tensor:
    """Normalize backend singleton axes before physical page recovery."""
    if kv_cache_fp8.ndim == 5:
        if kv_cache_fp8.shape[-2] != 1:
            raise ValueError(
                "HCU paged-MQA expects a singleton KV-head view, got "
                f"shape {tuple(kv_cache_fp8.shape)}"
            )
        kv_cache_fp8 = kv_cache_fp8.squeeze(-2)
    if kv_cache_fp8.ndim != 4:
        raise ValueError(
            "HCU paged-MQA expects a 4D kernel view, got "
            f"shape {tuple(kv_cache_fp8.shape)}"
        )
    if kv_cache_fp8.shape[1] == 1 and kv_cache_fp8.shape[2] != 1:
        kv_cache_fp8 = kv_cache_fp8.transpose(1, 2)
    return kv_cache_fp8


_BOLTOPS_PAGED_MQA_CONTRACT = (
    ("q_fp8", Parameter.POSITIONAL_OR_KEYWORD, Parameter.empty),
    ("kv_cache", Parameter.POSITIONAL_OR_KEYWORD, Parameter.empty),
    ("weights", Parameter.POSITIONAL_OR_KEYWORD, Parameter.empty),
    ("out_logits", Parameter.POSITIONAL_OR_KEYWORD, Parameter.empty),
    ("context_lens", Parameter.POSITIONAL_OR_KEYWORD, Parameter.empty),
    ("kv_indices", Parameter.POSITIONAL_OR_KEYWORD, Parameter.empty),
    ("max_model_len", Parameter.POSITIONAL_OR_KEYWORD, Parameter.empty),
    ("kv_block_size", Parameter.KEYWORD_ONLY, 1),
    ("preshuffle", Parameter.KEYWORD_ONLY, False),
    ("chunk_k", Parameter.KEYWORD_ONLY, None),
    ("total_cu_count", Parameter.KEYWORD_ONLY, None),
    ("split_kv", Parameter.KEYWORD_ONLY, None),
    ("waves_per_eu", Parameter.KEYWORD_ONLY, None),
    ("num_warps", Parameter.KEYWORD_ONLY, None),
    ("num_stages", Parameter.KEYWORD_ONLY, None),
    ("use_bucket", Parameter.KEYWORD_ONLY, False),
    ("bucket_tokens", Parameter.KEYWORD_ONLY, 2048),
    ("bucket_schedule", Parameter.KEYWORD_ONLY, None),
    ("batch_info", Parameter.KEYWORD_ONLY, None),
    ("fuse_output_init", Parameter.KEYWORD_ONLY, False),
)


@functools.lru_cache
def _load_boltops_paged_mqa_logits():
    """Resolve the audited public BoltOps sparse-indexer decode entry point."""
    try:
        module = importlib.import_module("boltops.mqa_logits")
    except ModuleNotFoundError as exc:
        if exc.name in {"boltops", "boltops.mqa_logits"}:
            return None
        raise
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Failed to import the installed BoltOps sparse decode backend"
        ) from exc

    kernel = getattr(module, "triton_fp8_paged_mqa_logits", None)
    if not callable(kernel):
        raise RuntimeError(
            "boltops.mqa_logits.triton_fp8_paged_mqa_logits is unavailable "
            "in the installed BoltOps package"
        )
    try:
        parameters = signature(kernel).parameters
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "boltops.mqa_logits.triton_fp8_paged_mqa_logits signature "
            "drifted from the audited BoltOps 0.1.0 contract"
        ) from exc
    actual_contract = tuple(
        (name, parameter.kind, parameter.default)
        for name, parameter in parameters.items()
    )
    if actual_contract != _BOLTOPS_PAGED_MQA_CONTRACT:
        raise RuntimeError(
            "boltops.mqa_logits.triton_fp8_paged_mqa_logits signature "
            "drifted from the audited BoltOps 0.1.0 contract"
        )
    return kernel


def _boltops_paged_mqa_inputs(
    q_fp8: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    batch_size: int,
    next_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Adapt exact per-query KPool ends without losing MTP row semantics."""
    if context_lens.shape == (batch_size,):
        return q_fp8, context_lens, block_tables
    if context_lens.shape == (batch_size, next_n):
        return (
            q_fp8.reshape(batch_size * next_n, 1, *q_fp8.shape[2:]),
            context_lens.reshape(batch_size * next_n).contiguous(),
            block_tables.repeat_interleave(next_n, dim=0),
        )
    raise ValueError(
        "BoltOps paged-MQA requires context_lens shaped [batch] or "
        f"[batch, next_n], got {tuple(context_lens.shape)}"
    )


def _lightop_paged_mqa_inputs(
    q_fp8: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    batch_size: int,
    next_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Give each LightOp MTP query its exact causal KPool end."""
    if next_n == 1:
        if context_lens.shape not in {(batch_size,), (batch_size, 1)}:
            raise ValueError(
                "LightOp paged-MQA requires context_lens shaped [batch] or "
                f"[batch, next_n], got {tuple(context_lens.shape)}"
            )
        return q_fp8, context_lens.reshape(batch_size).contiguous(), block_tables
    if context_lens.shape == (batch_size,):
        offsets = torch.arange(
            next_n,
            dtype=context_lens.dtype,
            device=context_lens.device,
        )
        context_lens = (
            context_lens[:, None] - next_n + 1 + offsets
        ).clamp_min(0)
    elif context_lens.shape != (batch_size, next_n):
        raise ValueError(
            "LightOp paged-MQA requires context_lens shaped [batch] or "
            f"[batch, next_n], got {tuple(context_lens.shape)}"
        )
    return (
        q_fp8.reshape(batch_size * next_n, 1, *q_fp8.shape[2:]),
        context_lens.reshape(batch_size * next_n).contiguous(),
        block_tables.repeat_interleave(next_n, dim=0),
    )


def _is_boltops_packed_paged_mqa_layout(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
) -> bool:
    """Return whether BoltOps can interpret the query and packed K-cache."""
    return (
        q.dtype.is_floating_point
        and q.element_size() == 1
        and kv_cache.element_size() == 1
        and kv_cache.shape[-1] == q.shape[-1] + 4
    )


_PAGED_MQA_LOGITS_WIDTH_ALIGN = 64


def _effective_paged_mqa_logits_width(
    context_lens: torch.Tensor | None,
    max_model_len: int,
) -> int:
    """Return the smallest legal paged-MQA logits width for this step.

    The decode scorers (deepgemm / aiter / LightOp) return a materialised fp32
    ``[rows, width]`` logits tensor filled up to ``width`` columns, so the width
    argument -- not the real context length -- dominates the kernel cost.
    Measured on gfx938 (rows=128, 3-run mean of a standalone sweep):

        real ctx=128,    width=128    -> 0.005 ms
        real ctx=128,    width=800000 -> 0.767 ms
        real ctx=131072, width=131072 -> 1.191 ms
        real ctx=131072, width=800000 -> 2.104 ms

    The public contract (op_test/test_paged_mqa_logits.py) only requires
    ``next_n <= context_lens[b] <= min(max_model_len, T * S)``, so passing the
    padded maximum context of this step is legal: every valid logit column is
    ``< context_lens[b]`` and every consumer reads ``row_end`` derived from the
    same context lens, never ``logits.shape[1]`` as max_model_len.

    CUDA-graph capture bakes the width into the replay buffers, so the
    model-wide value is kept there. Disable with
    ``VLLM_HCU_INDEXER_EFF_LOGITS_WIDTH=0``.
    """
    if (
        max_model_len <= 0
        or context_lens is None
        or not torch.is_tensor(context_lens)
        or context_lens.numel() == 0
        or not henvs.VLLM_HCU_INDEXER_EFF_LOGITS_WIDTH
    ):
        return max_model_len
    try:
        if torch.cuda.is_current_stream_capturing():
            return max_model_len
    except RuntimeError:
        # No CUDA context yet (CPU-only import path): keep the safe width.
        return max_model_len
    max_ctx = int(context_lens.max())
    if max_ctx <= 0 or max_ctx > max_model_len:
        return max_model_len
    align = _PAGED_MQA_LOGITS_WIDTH_ALIGN
    return min(((max_ctx + align - 1) // align) * align, max_model_len)


_SPARSE_MASK_SUPPORTED_HEADS = (8, 16, 32, 64)


def _sparse_mask_decode_scorer_supported(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    next_n: int,
    block_size: int,
    kcache_layout: str,
) -> bool:
    """Whether the sparse-mask decode scorer may replace the dense scorer.

    The sparse API takes ``q [B, 1, H, 128]`` only, page size 64, BF16/FP8 Q
    with packed FP8 (uint8) KV, token-major pages, and
    ``max_context_len == block_table.shape[1] * 64``. Anything else keeps the
    dense path. Gated by VLLM_HCU_INDEXER_SPARSE_MASK_SCORER (default off).
    """
    mode = henvs.VLLM_HCU_INDEXER_SPARSE_MASK_SCORER
    if mode in ("off", "0", "false", "no"):
        return False
    if mode == "auto":
        # Dense only pays for the width when it is frozen: inside a cudagraph
        # capture the width can no longer follow the step's real context, while
        # eager calls use the effective-width dense path and are faster.
        try:
            if not torch.cuda.is_current_stream_capturing():
                return False
        except RuntimeError:
            return False
    if kcache_layout != "normal" or block_size != 64 or next_n != 1:
        return False
    if q_fp8.dim() != 4 or q_fp8.shape[1] != 1 or q_fp8.shape[3] != 128:
        return False
    if q_fp8.dtype != torch.float8_e4m3fn or q_fp8.shape[2] not in _SPARSE_MASK_SUPPORTED_HEADS:
        return False
    if kv_cache_fp8.dtype is not torch.uint8 or kv_cache_fp8.shape[1] != 64:
        return False
    return _get_sparse_mask_paged_mqa_logits() is not None


def _get_sparse_mask_paged_mqa_logits():
    """Lazily resolve deepgemm's grouped sparse-mask MQA (page padding OK)."""
    global sparse_mask_paged_mqa_logits_fn
    if sparse_mask_paged_mqa_logits_fn is None:
        try:
            from deepgemm import page_mqa_logits_sparse_mask_grouped as fn
        except ImportError:
            return None
        sparse_mask_paged_mqa_logits_fn = fn
    return sparse_mask_paged_mqa_logits_fn


def _sparse_mask_decode_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
) -> torch.Tensor:
    """Run the grouped sparse-mask scorer and return its values view.

    Rows stay independent unless a uniform FULL graph descriptor guarantees
    eight consecutive queries per request across every compatible replay.
    Groups of four can then reuse KV; mixed, varlen and eager calls keep one.
    The API accepts a block-interleaved K-cache (page padding allowed).
    ``max_context_len`` must equal the block-table capacity in tokens.
    """
    fn = _get_sparse_mask_paged_mqa_logits()
    if fn is None:
        raise RuntimeError("sparse-mask paged MQA is unavailable")
    from vllm_hcu.v1.attention.ops.decode_scorer_group import (
        decode_scorer_group_size,
    )

    rows = int(q_fp8.shape[0])
    # The sparse API validates its inputs strictly: context_lens must be a
    # contiguous 1-D int32 [batch] tensor and the block table rows contiguous.
    # The decode metadata may hand us [batch, next_n] / sliced / int64 views.
    context_lens = (
        context_lens.reshape(-1)[:rows].to(dtype=torch.int32).contiguous()
    )
    if not block_tables.is_contiguous():
        block_tables = block_tables.contiguous()
    if not q_fp8.is_contiguous():
        q_fp8 = q_fp8.contiguous()
    max_context_len = int(block_tables.shape[1]) * 64
    values, _mask = fn(
        q_fp8,
        kv_cache_fp8,
        weights.float().contiguous(),
        context_lens,
        block_tables,
        max_context_len,
        clean_logits=True,
        num_warps=4,
        group_size=decode_scorer_group_size(rows, int(q_fp8.shape[2])),
    )
    # Valid logits live in [0, context_lens[b]) and every consumer is bounded
    # by row_end derived from the same lens, so the values buffer is consumed
    # like dense logits; the INT16 mask is only needed by mask-aware top-k.
    return values


def rocm_fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
    *,
    force_aiter_triton: bool = False,
    kcache_layout: str = "preshuffle",
) -> torch.Tensor:
    """Compute FP8 MQA logits using paged KV-cache.

    Args:
        q_fp8: Query tensor of shape [B, next_n, H, D]. Casted to
            `torch.float8_e4m3fn` by caller.
        kv_cache_fp8: Paged KV-cache in packed FP8+scale layout. The first two
            dimensions are [num_blocks, block_size]; backend layout views may
            add singleton dimensions before the packed D+4 dimension. The last
            4 bytes per (block,pos) store the `float` dequant scale.
        weights: Tensor of shape [B * next_n, H], dtype `torch.float32`.
        context_lens: Tensor of shape [B] or [B, next_n], dtype int32;
            effective context length per batch element or per query token.
        block_tables: Tensor of shape [B, max_blocks], dtype int32; maps logical
            block indices to physical blocks in the paged cache.
        schedule_metadata: Returned by `get_paged_mqa_logits_metadata`;
            used to distribute work across SMs.
        max_model_len: Maximum sequence length used to size the logits output.
        kcache_layout: Page layout of gfx938 caches with block_size > 1:
            "preshuffle" (16x16 tiles) or "normal" (token-major). "normal"
            is rejected on other platforms.

    Returns:
        Logits tensor of shape [B * next_n, max_model_len], dtype
        `torch.float32`.
    """
    from vllm._aiter_ops import rocm_aiter_ops

    if kcache_layout not in henvs.INDEXER_KCACHE_LAYOUTS:
        raise ValueError(f"Unsupported indexer K-cache layout: {kcache_layout!r}")
    batch_size, next_n = q_fp8.shape[:2]
    kv_cache_fp8 = _paged_mqa_cache_kernel_view(kv_cache_fp8)
    # Size the logits buffer by this step's padded max context (see
    # _effective_paged_mqa_logits_width); model-wide inside graph capture.
    out_width = _effective_paged_mqa_logits_width(
        context_lens, max_model_len
    )
    is_gfx938 = on_gfx938()
    if is_gfx938:
        kv_cache_fp8 = _indexer_cache_as_hipc_view(kv_cache_fp8)
    elif kcache_layout == "normal":
        raise ValueError("kcache_layout='normal' is only supported on gfx938")
    block_size = kv_cache_fp8.shape[1]

    if is_gfx938 and block_size not in (1, 16, 32, 64):
        raise ValueError(f"Unsupported preshuffled KPool page size: {block_size}")
    boltops_row_major = not (
        is_gfx938 and block_size != 1 and kcache_layout == "preshuffle"
    )
    boltops_packed_layout = _is_boltops_packed_paged_mqa_layout(
        q_fp8, kv_cache_fp8
    )
    if (
        not henvs.custom_ops_enabled()
        and boltops_row_major
        and boltops_packed_layout
        and block_size in (1, 64)
    ):
        boltops_paged_mqa_logits = _load_boltops_paged_mqa_logits()
        if boltops_paged_mqa_logits is not None:
            (
                kernel_q_fp8,
                kernel_context_lens,
                kernel_block_tables,
            ) = _boltops_paged_mqa_inputs(
                q_fp8, context_lens, block_tables, batch_size, next_n
            )
            fuse_output_init = block_size == 64
            output_factory = torch.empty if fuse_output_init else torch.full
            output_args = (
                ((batch_size * next_n, out_width),)
                if fuse_output_init
                else ((batch_size * next_n, out_width), float("-inf"))
            )
            out_logits = output_factory(
                *output_args,
                device=q_fp8.device,
                dtype=torch.float32,
            )
            logger.info_once(
                "VLLM_HCU_USE_CUSTOM_OPS=0: using BoltOps Triton "
                "sparse-indexer decode paged-MQA"
            )
            return boltops_paged_mqa_logits(
                kernel_q_fp8,
                kv_cache_fp8,
                weights.float().contiguous(),
                out_logits,
                kernel_context_lens,
                kernel_block_tables,
                out_width,
                kv_block_size=block_size,
                preshuffle=False,
                fuse_output_init=fuse_output_init,
            )
        logger.warning_once(
            "VLLM_HCU_USE_CUSTOM_OPS=0: BoltOps paged MQA is unavailable; "
            "using the existing sparse-indexer decode backend"
        )
    custom_ops_enabled = henvs.custom_ops_enabled()
    effective_force_aiter = custom_ops_enabled and force_aiter_triton
    use_aiter = effective_force_aiter or (
        custom_ops_enabled and rocm_aiter_ops.is_enabled()
    )
    if is_gfx938 and block_size != 1:
        if kcache_layout == "normal":
            # Token-major pages: LightOp or aiter paged_mqa_logits both read
            # them directly. Neither accepts per-query [B, next_n] lengths,
            # so each MTP verify token becomes its own batch row.
            if _sparse_mask_decode_scorer_supported(
                q_fp8, kv_cache_fp8, next_n, block_size, kcache_layout
            ):
                logger.info_once(
                    "gfx938 normal-layout sparse-indexer decode scoring: "
                    "using deepgemm sparse-mask paged_mqa_logits (real-context "
                    "cost, independent of the frozen logits width)"
                )
                return _sparse_mask_decode_logits(
                    q_fp8,
                    kv_cache_fp8,
                    weights,
                    context_lens,
                    block_tables,
                )
            q_fp8, context_lens, block_tables = _lightop_paged_mqa_inputs(
                q_fp8,
                context_lens,
                block_tables,
                batch_size,
                next_n,
            )
            if henvs.indexer_scorer() == "deepgemm":
                deepgemm_paged_mqa_logits = _get_deepgemm_paged_mqa_logits()
                # deepgemm's paged MQA requires only page-internal
                # contiguity: the shared K-cache backing's block-interleaved
                # as_strided views (strides like (L*page, 132, 132, 1)) are
                # accepted as-is, no copy or block-table remap.
                if (
                    deepgemm_paged_mqa_logits is not None
                    and q_fp8.is_contiguous()
                    and kv_cache_fp8.stride()[-1] == 1
                ):
                    logger.info_once(
                        "gfx938 normal-layout sparse-indexer decode "
                        "scoring: using deepgemm paged_mqa_logits"
                    )
                    # clean_logits=False skips the scorer's internal
                    # full-logit clamp pass. All HCU decode consumers are
                    # row-bounded (top-k reads [0, row_end) derived from the
                    # same context lens) or gather already-selected columns
                    # (DCP merge), so uncleaned tail values are never read.
                    return deepgemm_paged_mqa_logits(
                        q_fp8,
                        kv_cache_fp8,
                        weights.float().contiguous(),
                        context_lens,
                        block_tables,
                        out_width,
                        clean_logits=henvs.VLLM_HCU_INDEXER_DECODE_CLEAN_LOGITS,
                    )
                logger.warning_once(
                    "VLLM_HCU_INDEXER_SCORER=deepgemm: deepgemm "
                    "paged_mqa_logits is unavailable; using LightOp"
                )
            if effective_force_aiter or henvs.indexer_scorer() == "aiter":
                aiter_paged_mqa_logits = _get_aiter_paged_mqa_logits()
                kv_uint8 = (
                    kv_cache_fp8
                    if kv_cache_fp8.dtype is torch.uint8
                    else kv_cache_fp8.view(torch.uint8)
                )
                # aiter's eager entry validates full contiguity
                # (paged_mqa_logits.cu:131). The shared K-cache backing yields
                # per-layer as_strided views whose block stride carries other
                # layers' pages (strides like (X, 132, 132, 1) with
                # X > block_size * 132), so aiter only engages when the
                # resolved layout exposes dense, unpadded pages.
                if (
                    aiter_paged_mqa_logits is not None
                    and kv_uint8.is_contiguous()
                    and q_fp8.is_contiguous()
                ):
                    logger.info_once(
                        "gfx938 normal-layout sparse-indexer decode "
                        "scoring: using aiter paged_mqa_logits (fp8 MMAC)"
                    )
                    return aiter_paged_mqa_logits(
                        q_fp8,
                        kv_uint8,
                        weights.float().contiguous(),
                        context_lens,
                        block_tables,
                        out_width,
                        clean_logits=henvs.VLLM_HCU_INDEXER_DECODE_CLEAN_LOGITS,
                    )
                logger.warning_once(
                    "VLLM_HCU_INDEXER_SCORER=aiter: aiter paged_mqa_logits "
                    "requires a fully contiguous K-cache view "
                    f"(got strides {kv_uint8.stride()} for shape "
                    f"{tuple(kv_uint8.shape)}); using LightOp"
                )
            return _get_lightop_attention().paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights.float().contiguous(),
                context_lens,
                block_tables,
                schedule_meta=None,
                max_context_len=out_width,
                clean_logits=False,
            )
        if effective_force_aiter:
            raise RuntimeError(
                "AITER paged-MQA does not support gfx938 preshuffled KPool pages"
            )
        return gfx938_fp8_paged_mqa_logits(
            q_fp8,
            kv_cache_fp8,
            weights,
            context_lens,
            block_tables,
            out_width,
        )

    aiter_paged_mqa_logits_module = None
    if use_aiter:
        aiter_paged_mqa_logits_module = paged_mqa_logits_module()
    if effective_force_aiter and aiter_paged_mqa_logits_module is None:
        raise RuntimeError(
            "HCU GLM5Next sparse decode requires the packaged AITER "
            "pa_mqa_logits Triton module"
        )

    if aiter_paged_mqa_logits_module is not None:
        if _ON_GFX942:
            deepgemm_fp8_paged_mqa_logits = (
                aiter_paged_mqa_logits_module.deepgemm_fp8_paged_mqa_logits
            )
            batch_size, next_n, heads, _ = q_fp8.shape
            out_logits = torch.full(
                [batch_size * next_n, out_width],
                float("-inf"),
                device="cuda",
                dtype=torch.float32,
            )
            deepgemm_fp8_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                out_logits,
                context_lens,
                block_tables,
                out_width,
                ChunkK=256,
                Preshuffle=block_size == 64,
                KVBlockSize=block_size,
                WavePerEU=2,
            )
            return out_logits
        deepgemm_fp8_paged_mqa_logits_stage1 = (
            aiter_paged_mqa_logits_module.deepgemm_fp8_paged_mqa_logits_stage1
        )
        batch_size, next_n, heads, _ = q_fp8.shape
        out_qk = torch.full(
            (heads, batch_size * next_n, out_width),
            float("-inf"),
            device="cuda",
            dtype=torch.float32,
        )
        deepgemm_fp8_paged_mqa_logits_stage1(
            q_fp8,
            kv_cache_fp8,
            weights,
            out_qk,
            context_lens,
            block_tables,
            out_width,
            ChunkQ=heads,
        )
        return out_qk.sum(dim=0)
    elif is_gfx938 and block_size == 1:
        # One-token pages are identical in both layouts.
        return fp8_paged_mqa_logits_torch(
            q_fp8, kv_cache_fp8, weights, context_lens, block_tables, out_width
        )
    elif current_platform.is_rocm():
        q_fp8, context_lens, block_tables = _lightop_paged_mqa_inputs(
            q_fp8,
            context_lens,
            block_tables,
            batch_size,
            next_n,
        )
        return _get_lightop_attention().paged_mqa_logits(
            q_fp8, 
            kv_cache_fp8, 
            weights.float().contiguous(),
            context_lens, 
            block_tables,
            None, 
            out_width, 
            False,
        )
    else:
        return fp8_paged_mqa_logits_torch(
            q_fp8, kv_cache_fp8, weights, context_lens, block_tables, out_width
        )


# Take from https://github.com/deepseek-ai/DeepGEMM/blob/main/tests/test_attention.py#L84
def fp8_mqa_logits_torch(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor | None],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    """Compute FP8 MQA logits for a single sequence without KV paging.

    Args:
        q: Query tensor of shape [M, H, D], with the same FP8 or BF16/FP16
            data path as `k_fp8`.
        kv: Tuple `(k_fp8, k_scales)` where `k_fp8` has shape [N, D]. For
            FP8, `k_scales` has shape [N] (or [N, 1]) and dtype
            `torch.float32`; for the BF16/FP16 fallback it is `None`.
        weights: weights of shape [M, H], dtype `torch.float32`.
        cu_seqlen_ks: Start indices (inclusive) for valid K per query position,
            shape [M], dtype int32.
        cu_seqlen_ke: End indices (exclusive) for valid K per query position,
            shape [M], dtype int32.

    Returns:
        Logits tensor of shape [M, N], dtype `torch.float32`.
    """
    k_fp8, scale = kv
    num_queries, heads, dim = q.shape
    num_keys = k_fp8.shape[0]
    if scale is not None:
        scale = scale.reshape(-1)
    logits = torch.empty(
        (num_queries, num_keys), dtype=torch.float32, device=q.device
    )
    # The caller budgets the final M*N logits, not an H*M*N score tensor.
    # Tile Q and K while keeping the full head reduction and BF16 dot-product
    # semantics. Shape-only loop bounds also allow CUDA/HIP Graph replay.
    for query_start in range(0, num_queries, 64):
        query_end = min(query_start + 64, num_queries)
        query_count = query_end - query_start
        query = q[query_start:query_end].to(torch.bfloat16)
        query_weights = weights[query_start:query_end].T.unsqueeze(-1)
        # Account for BF16 + FP32 scores, converted K, masks and reduced
        # logits. The final output and backend GEMM workspace are separate.
        bytes_per_key = heads * query_count * 6 + dim * 2 + query_count * 8
        keys_per_chunk = max(1, min(1024, (8 * 1024 * 1024) // bytes_per_key))
        for key_start in range(0, num_keys, keys_per_chunk):
            key_end = min(key_start + keys_per_chunk, num_keys)
            keys = k_fp8[key_start:key_end].to(torch.bfloat16)
            scores = torch.einsum("mhd,nd->hmn", query, keys).float()
            if scale is not None:
                scores.mul_(scale[None, None, key_start:key_end])
            scores.relu_().mul_(query_weights)
            reduced = scores.sum(dim=0)
            offsets = torch.arange(key_start, key_end, device=q.device)
            invalid = (
                offsets[None, :] < cu_seqlen_ks[query_start:query_end, None]
            ) | (
                offsets[None, :] >= cu_seqlen_ke[query_start:query_end, None]
            )
            reduced.masked_fill_(invalid, float("-inf"))
            logits[query_start:query_end, key_start:key_end].copy_(reduced)
            # Do not retain the previous tile during the next GEMM allocation.
            del scores, reduced, keys, invalid
    return logits


@functools.lru_cache
def mqa_logits_module():
    mqa_logits_module_path = None
    if find_spec("aiter.ops.triton.fp8_mqa_logits") is not None:
        mqa_logits_module_path = "aiter.ops.triton.fp8_mqa_logits"
    elif find_spec("aiter.ops.triton.attention.fp8_mqa_logits") is not None:
        mqa_logits_module_path = "aiter.ops.triton.attention.fp8_mqa_logits"

    if mqa_logits_module_path is not None:
        try:
            module = importlib.import_module(mqa_logits_module_path)
            return module
        except ImportError:
            return None
    return None


_BOLTOPS_MQA_PARAMETERS = (
    "Q",
    "KV",
    "kv_scales",
    "weights",
    "cu_starts",
    "cu_ends",
    "D_out",
    "backend",
)


@functools.lru_cache
def _load_boltops_mqa_logits():
    """Resolve the audited BoltOPs sparse-indexer prefill entry point."""
    try:
        module = importlib.import_module("boltops.mqa_logits")
    except ModuleNotFoundError as exc:
        if exc.name not in {"boltops", "boltops.mqa_logits"}:
            raise
        return None

    kernel = getattr(module, "triton_mqa_logits", None)
    if not callable(kernel):
        raise RuntimeError(
            "boltops.mqa_logits.triton_mqa_logits is unavailable in the "
            "installed BoltOPs package"
        )
    parameters = signature(kernel).parameters
    if (
        tuple(parameters) != _BOLTOPS_MQA_PARAMETERS
        or parameters["D_out"].kind is not Parameter.KEYWORD_ONLY
        or parameters["D_out"].default is not None
        or parameters["backend"].kind is not Parameter.KEYWORD_ONLY
        or parameters["backend"].default is not None
    ):
        raise RuntimeError(
            "boltops.mqa_logits.triton_mqa_logits signature drifted from "
            "the audited BoltOPs 0.1.0 contract"
        )
    return kernel


def _mqa_scale_for_k(
    k: torch.Tensor,
    scale: torch.Tensor | None,
) -> torch.Tensor | None:
    """Keep per-key scales for quantized K, independent of device family."""
    if k.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return None
    return scale


def rocm_fp8_mqa_logits(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    *,
    force_aiter_triton: bool = False,
) -> torch.Tensor:
    """Compute FP8 MQA logits for a single sequence without KV paging.

    Args:
        q: Query tensor of shape [M, H, D]. Casted to
            `torch.float8_e4m3fn` by caller.
        kv: Tuple `(k_fp8, k_scales)` where `k_fp8` has shape [N, D] with
            dtype `torch.float8_e4m3fn` and `k_scales` has shape [N] (or
            [N, 1]) with dtype `torch.float32`.
        weights: weights of shape [M, H], dtype `torch.float32`.
        cu_seqlen_ks: Start indices (inclusive) for valid K per query position,
            shape [M], dtype int32.
        cu_seqlen_ke: End indices (exclusive) for valid K per query position,
            shape [M], dtype int32.

    Returns:
        Logits tensor of shape [M, N], dtype `torch.float32`.
    """

    if not henvs.custom_ops_enabled():
        boltops_mqa_logits = _load_boltops_mqa_logits()
        if boltops_mqa_logits is None:
            logger.warning_once(
                "VLLM_HCU_USE_CUSTOM_OPS=0: BoltOPs MQA is unavailable; "
                "using the vllm_hcu Torch sparse-indexer prefill reference"
            )
            k_fp8, scale = kv
            kernel_scale = _mqa_scale_for_k(k_fp8, scale)
            return fp8_mqa_logits_torch(
                q,
                (k_fp8, kernel_scale),
                weights,
                cu_seqlen_ks,
                cu_seqlen_ke,
            )
        logger.info_once(
            "VLLM_HCU_USE_CUSTOM_OPS=0: using BoltOPs Triton "
            "sparse-indexer prefill MQA"
        )
        k_fp8, scale = kv
        kernel_scale = _mqa_scale_for_k(k_fp8, scale)
        return boltops_mqa_logits(
            q,
            k_fp8,
            kernel_scale,
            weights.float().contiguous(),
            cu_seqlen_ks,
            cu_seqlen_ke,
        )

    # TODO(ganyi): Temporarily workaround, will remove the module check and reference
    # path after aiter merge this kernel into main
    from vllm._aiter_ops import rocm_aiter_ops

    aiter_mqa_logits_module = None
    if force_aiter_triton or rocm_aiter_ops.is_enabled():
        aiter_mqa_logits_module = mqa_logits_module()
    if force_aiter_triton and aiter_mqa_logits_module is None:
        raise RuntimeError(
            "HCU GLM5Next sparse prefill requires the packaged AITER "
            "fp8_mqa_logits Triton module"
        )

    if aiter_mqa_logits_module is not None:
        fp8_mqa_logits = aiter_mqa_logits_module.fp8_mqa_logits
        k_fp8, scale = kv
        return fp8_mqa_logits(q, k_fp8, scale, weights, cu_seqlen_ks, cu_seqlen_ke)
    elif current_platform.is_rocm():
        k_fp8, scale = kv
        kernel_scale = scale if on_gfx938() else None
        return _get_lightop_attention().mqa_logits(
            q,
            k_fp8,
            weights.float().contiguous(),
            cu_seqlen_ks,
            cu_seqlen_ke,
            kernel_scale,
        )
        # mqa_logits_inner_chunked(
        #     chunk,
        #     q_fp8,
        #     k_fp8,
        #     weights,
        #     scale,
        #     topk_indices_buffer,
        #     topk_tokens,
        # )
    else:
        return fp8_mqa_logits_torch(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke)


def _topk_indices_torch(
    logits: torch.Tensor,
    topk_tokens: int,
    row_starts: torch.Tensor | None = None,
    row_ends: torch.Tensor | None = None,
) -> torch.Tensor:
    """Torch fallback matching sparse-MLA top-k range/index semantics.

    The native prefill selector receives [row_start, row_end) and returns
    positions relative to row_start. LightOp MQA can leave values outside
    that interval finite when clean_logits is disabled, so mask them before
    selecting. For rows shorter than topk, the native selector returns all
    valid positions in sequence order.
    """
    if logits.dim() != 2:
        raise RuntimeError(
            f"Torch sparse-MLA topk expects 2D logits, got {logits.shape}"
        )

    if row_ends is None:
        num_rows = logits.shape[0]
        starts = torch.zeros(num_rows, dtype=torch.int64, device=logits.device)
        ends = torch.full(
            (num_rows,), logits.shape[1], dtype=torch.int64, device=logits.device
        )
    else:
        num_rows = int(row_ends.numel())
        if logits.shape[0] != num_rows:
            if logits.shape[1] == num_rows:
                logits = logits.transpose(0, 1)
            else:
                raise RuntimeError(
                    "Torch sparse-MLA topk logits/query row mismatch: "
                    f"logits={tuple(logits.shape)}, rows={num_rows}"
                )
        starts = (
            torch.zeros_like(row_ends)
            if row_starts is None
            else row_starts
        )
        starts = starts.to(device=logits.device, dtype=torch.int64).reshape(-1)
        ends = row_ends.to(device=logits.device, dtype=torch.int64).reshape(-1)
        starts = starts[:num_rows].clamp(0, logits.shape[1])
        ends = ends[:num_rows].clamp(0, logits.shape[1])
        ends = torch.maximum(ends, starts)

    row_lens = (ends - starts).clamp_min(0)
    cols = torch.arange(logits.shape[1], device=logits.device)
    valid = (cols.unsqueeze(0) >= starts.unsqueeze(1)) & (
        cols.unsqueeze(0) < ends.unsqueeze(1)
    )
    masked_logits = logits.masked_fill(~valid, float("-inf"))

    k = min(topk_tokens, logits.shape[-1])
    values, indices = torch.topk(masked_logits, k=k, dim=-1)
    indices = indices.to(torch.int64) - starts.unsqueeze(1)
    indices = indices.to(torch.int32)
    indices = torch.where(
        values == float("-inf"),
        torch.full_like(indices, -1, dtype=torch.int32),
        indices,
    )
    if k == topk_tokens:
        selected = indices
    else:
        selected = torch.full(
            (num_rows, topk_tokens),
            -1,
            dtype=torch.int32,
            device=logits.device,
        )
        selected[:, :k] = indices

    # When every valid position is requested, preserve the native selector's
    # deterministic sequence order instead of sorting by score.
    seq = torch.arange(topk_tokens, device=logits.device, dtype=torch.int32)
    seq = seq.unsqueeze(0).expand(num_rows, -1)
    all_valid = torch.where(
        seq < row_lens.unsqueeze(1),
        seq,
        torch.full_like(seq, -1),
    )
    return torch.where(
        (row_lens <= topk_tokens).unsqueeze(1),
        all_valid,
        selected,
    )


def _decode_row_ends_from_seq_lens(
    seq_lens: torch.Tensor,
    next_n: int,
    num_rows: int,
) -> torch.Tensor:
    """Match top_k_per_row_decode's effective row length calculation."""
    if seq_lens.dim() == 2:
        return torch.clamp(seq_lens.reshape(-1)[:num_rows], min=0)

    flat_seq_lens = seq_lens.reshape(-1)
    if flat_seq_lens.numel() * next_n == num_rows and next_n > 1:
        offsets = torch.arange(
            next_n, dtype=flat_seq_lens.dtype, device=flat_seq_lens.device
        )
        row_ends = flat_seq_lens.unsqueeze(1) - next_n + offsets + 1
        return torch.clamp(row_ends.reshape(-1)[:num_rows], min=0)
    return torch.clamp(flat_seq_lens[:num_rows], min=0)


def _use_lightop_sparse_mla_topk() -> bool:
    return (
        henvs.VLLM_HCU_USE_CUSTOM_OPS
        and henvs.VLLM_HCU_USE_LIGHTOP_SPARSE_MLA_TOPK
    )


def _lightop_topk_indices_prefill(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
) -> None:
    num_rows = topk_indices.shape[0]
    if logits.dim() != 2:
        raise RuntimeError(f"Prefill topk expects 2D logits, got {logits.shape}")
    if logits.shape[0] != num_rows:
        if logits.shape[1] == num_rows:
            logits = logits.transpose(0, 1)
        else:
            raise RuntimeError(
                "Prefill topk logits/query row mismatch: "
                f"logits={tuple(logits.shape)}, "
                f"topk_indices={tuple(topk_indices.shape)}"
            )

    max_seq_len = logits.shape[1]
    logits = logits.contiguous()
    row_starts_i32 = (
        row_starts.to(device=logits.device, dtype=torch.int32)
        .reshape(-1)[:num_rows]
        .clamp(0, max_seq_len)
    )
    row_ends_i32 = (
        row_ends.to(device=logits.device, dtype=torch.int32)
        .reshape(-1)[:num_rows]
        .clamp(0, max_seq_len)
    )
    row_ends_i32 = torch.maximum(row_ends_i32, row_starts_i32)
    topk_out = (
        topk_indices
        if topk_indices.is_contiguous()
        else torch.empty(
            topk_indices.shape,
            dtype=topk_indices.dtype,
            device=topk_indices.device,
        )
    )
    _get_lightop_attention().top_k_per_row_prefill(
        logits,
        row_starts_i32,
        row_ends_i32,
        topk_out,
        num_rows,
        logits.stride(0),
        logits.stride(1),
        topk_tokens,
    )
    if topk_out is not topk_indices:
        topk_indices.copy_(topk_out)


@functools.lru_cache(maxsize=1)
def _get_exact_decode_topk():
    try:
        from lightop.fuse_topk_transform import topk_transform_ragged_v2
    except ImportError:
        logger.warning_once(
            "LightOp exact ragged decode TopK is unavailable; using legacy decode TopK."
        )
        return None
    return topk_transform_ragged_v2


def _lightop_topk_indices_decode(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    next_n: int,
    topk_indices: torch.Tensor,
    topk_tokens: int,
) -> None:
    if next_n == 1:
        # Decode metadata contains nonnegative context lengths. Native top-k
        # handles empty rows, so this path needs no separate clamp kernel.
        # In particular this is the grouped sparse-mask scorer's decode path.
        row_ends = seq_lens.reshape(-1)[:logits.shape[0]]
    else:
        row_ends = _decode_row_ends_from_seq_lens(seq_lens, next_n, logits.shape[0])
    row_ends = row_ends.to(device=logits.device, dtype=torch.int32).contiguous()
    if topk_tokens in (1024, 2048) and henvs.indexer_decode_topk() == "exact":
        exact_topk = _get_exact_decode_topk()
        if exact_topk is not None:
            # Legacy radix selection repeatedly refines tied score buckets:
            # 128K equal scores take ~1 ms and can lose the rare larger scores.
            # This exact core handles ties and underfilled/empty rows on device,
            # using actual row lengths with no host sync or full-width clamp.
            exact_topk(logits, row_ends, out_offsets=torch.zeros_like(row_ends),
                       out_indices=topk_indices)
            return
    _get_lightop_attention().top_k_per_row_decode(
        logits,
        1,
        row_ends,
        topk_indices,
        logits.shape[0],
        logits.stride(0),
        logits.stride(1),
        topk_tokens,
    )


def _indexer_prefill_k_dtype(kv_cache: torch.Tensor, k: torch.Tensor | None):
    return (
        current_platform.fp8_dtype()
        if not current_platform.is_rocm() or on_gfx938()
        else kv_cache.dtype if k is None else k.dtype
    )


def _allocate_indexer_prefill_k(total_seq_lens, head_dim, device, dtype):
    # Gather writes directly into separate contiguous K and scale buffers.
    # Keep profiling and inference on the same allocation contract.
    return (
        torch.empty((total_seq_lens, head_dim), device=device, dtype=dtype),
        torch.empty((total_seq_lens, 4), device=device, dtype=torch.uint8),
    )


def _indexer_prefill_profile_tokens(
    config, total_seq_lens: int, max_model_len: int
) -> int:
    """Bound unsharded gather rows by the configured resident requests.

    The legacy 40-context workspace limit can exceed the entire scheduler
    batch. Keep that limit under context parallelism, where a rank can gather
    requests from peers; otherwise include speculative lookahead and generous
    128-token per-request rounding in the scheduler bound.
    """
    parallel = config.parallel_config
    if (
        parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        return total_seq_lens
    per_request = max_model_len + config.num_speculative_tokens
    per_request = (per_request + 127) // 128 * 128
    return min(total_seq_lens, config.scheduler_config.max_num_seqs * per_request)


def rocm_aiter_sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_fp8: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
) -> torch.Tensor:
    device = hidden_states.device if k is None else k.device
    _k, _k_scale = _allocate_indexer_prefill_k(
        total_seq_lens, head_dim, device, _indexer_prefill_k_dtype(kv_cache, k)
    )
    # The prefill chunk builder bounds FP32 logits by this byte budget.
    # Reserve it alongside gathered K, as in the actual prefill path.
    _logits = torch.empty(
        envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024,
        device=device,
        dtype=torch.uint8,
    )
    # Account for the maximum padded Top-K staging allocation during memory
    # profiling.  The runtime scratch is allocated only for variable-length
    # decode batches, but its peak size is bounded by max_num_batched_tokens.
    scratch_device = (
        topk_indices_buffer.device
        if topk_indices_buffer is not None
        else hidden_states.device
    )
    scratch_dtype = (
        topk_indices_buffer.dtype
        if topk_indices_buffer is not None
        else torch.int32
    )
    _padded_topk = torch.empty(
        (hidden_states.shape[0], topk_tokens),
        dtype=scratch_dtype,
        device=scratch_device,
    )
    return topk_indices_buffer


def _indexer_cache_as_hipc_view(kv_cache: torch.Tensor) -> torch.Tensor:
    """Restore the physical page axis expected by the HIPC indexer kernels.

    vLLM may expose the official KV-cache backing as a collapsed
    ``[num_blocks, 1, packed_dim]`` view while retaining a full physical page
    in the block stride. HIPC derives its page size from ``size(1)``, so recover
    that axis without copying. Do not reinterpret regular or padded views.
    """
    if kv_cache.ndim < 3 or kv_cache.size(1) != 1:
        return kv_cache

    block_stride = kv_cache.stride(0)
    token_stride = kv_cache.stride(1)
    if token_stride <= 0 or block_stride <= token_stride:
        return kv_cache
    if block_stride % token_stride != 0:
        return kv_cache

    block_size = block_stride // token_stride
    return kv_cache.as_strided(
        size=(kv_cache.size(0), block_size, *kv_cache.shape[2:]),
        stride=(block_stride, token_stride, *kv_cache.stride()[2:]),
    )


def _indexer_cache_as_bf16_nhd_view(
    kv_cache: torch.Tensor, head_dim: int
) -> torch.Tensor:
    """Return the zero-copy 3D NHD view used by the BF16 Triton kernels.

    vLLM 0.28 exposes each layer as logical ``[B, H, N, C]`` regardless of
    whether the resolved physical layout is LBNHC or LBHNC. The sparse
    indexer has one KV head, so remove that singleton logical head axis. Keep
    compatibility with the legacy 3D view, including its collapsed page axis.
    """
    if kv_cache.ndim == 4:
        if kv_cache.size(1) != 1:
            raise ValueError(
                "BF16 sparse-indexer cache requires exactly one KV head; "
                f"got shape {tuple(kv_cache.shape)}"
            )
        kv_cache = kv_cache.squeeze(1)
    elif kv_cache.ndim == 3:
        kv_cache = _indexer_cache_as_hipc_view(kv_cache)
    else:
        raise ValueError(
            "BF16 sparse-indexer cache must be a 3D legacy or 4D logical "
            f"view; got shape {tuple(kv_cache.shape)}"
        )

    if kv_cache.ndim != 3 or kv_cache.size(2) != head_dim:
        raise ValueError(
            "BF16 sparse-indexer cache head_dim must match k; "
            f"got shape {tuple(kv_cache.shape)} and head_dim={head_dim}"
        )
    return kv_cache


def _indexer_kcache_layout_normal() -> bool:
    """True when gfx938 selects the token-major decode scorer path.

    Gated by VLLM_HCU_INDEXER_KCACHE_LAYOUT=normal. The gfx938 C++ insert
    and prefill gather always read/write token-major pages, so this env
    only routes the decode scorer to the LightOp normal-layout kernel.
    All DP ranks must set the same env: a mixed scorer layout silently
    degrades accuracy.
    """
    return on_gfx938() and henvs.indexer_kcache_layout() == "normal"


def rocm_aiter_sparse_attn_indexer_native(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_fp8: torch.Tensor,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
) -> torch.Tensor:
    # careful! this will be None in dummy run
    attn_metadata = get_forward_context().attn_metadata
    fp8_dtype = _indexer_prefill_k_dtype(kv_cache, k)
    from vllm import _custom_ops as ops
    from vllm.utils.torch_utils import _resolve_layer_name

    k_cache_prefix = _resolve_layer_name(k_cache_prefix)
    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        return rocm_aiter_sparse_attn_indexer_fake(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q_fp8,
            k,
            weights,
            quant_block_size,
            scale_fmt,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
        )
    layer_attn_metadata = attn_metadata[k_cache_prefix]
    assert isinstance(layer_attn_metadata, DeepseekV32IndexerMetadata)
    assert topk_indices_buffer is not None
    assert scale_fmt is not None
    slot_mapping = layer_attn_metadata.slot_mapping[:layer_attn_metadata.num_kv_actual_tokens]
    has_decode = layer_attn_metadata.num_decodes > 0
    has_prefill = layer_attn_metadata.num_prefills > 0
    # CUDA-graph memory profiling can retain the synthetic prefill count while
    # the indexer builder intentionally emits no real chunks.  There is no KV
    # to gather or top-k work to perform for that profile-only shape.
    if has_prefill:
        profile_prefill = layer_attn_metadata.prefill
        if profile_prefill is not None and not profile_prefill.chunks:
            has_prefill = False
    num_decode_tokens = layer_attn_metadata.num_decode_tokens
    device = hidden_states.device if k is None else k.device
    # HIPC cache writer/gather require the physical page axis. Keep the
    # official view unchanged for the LightOp paged-MQA decode contract.
    hipc_kv_cache = _indexer_cache_as_hipc_view(kv_cache)

    # during speculative decoding, k may be padded to the CUDA graph batch
    # size while slot_mapping only covers actual tokens.
    num_tokens = slot_mapping.shape[0]
    if k is not None:
        k = k[:num_tokens]
    elif not skip_k_cache_insert:
        raise ValueError("k must be provided when skip_k_cache_insert is False")

    normal_layout = _indexer_kcache_layout_normal()
    if normal_layout:
        logger.info_once(
            "gfx938 sparse-indexer decode scorer: LightOp normal-layout "
            "path (VLLM_HCU_INDEXER_KCACHE_LAYOUT=normal). All DP ranks "
            "must set the same env; a mixed scorer layout silently "
            "degrades accuracy."
        )
    if not skip_k_cache_insert:
        if not current_platform.is_rocm() or on_gfx938():
            # gfx938 C++ op writes token-major (normal) pages; the layout
            # env only selects the decode scorer below.
            ops.indexer_k_quant_and_cache(
                k,
                hipc_kv_cache,
                slot_mapping,
                quant_block_size,
                scale_fmt,
            )
        else:
            indexer_k_bf16_cache_triton(
                k,
                kv_cache,
                slot_mapping,
            )
            # indexer_k_quant_and_cache_triton(
            #     k,
            #     kv_cache,
            #     slot_mapping,
            #     quant_block_size,
            #     scale_fmt,
            # )

    topk_indices_buffer[: hidden_states.shape[0]] = -1
    if has_prefill:
        prefill_metadata = layer_attn_metadata.prefill
        assert prefill_metadata is not None
        max_local_total_seq_lens = max(
            getattr(
                chunk,
                "max_local_total_seq_lens",
                chunk.total_seq_lens,
            )
            for chunk in prefill_metadata.chunks
        )
        k_fp8_full, k_scale_full = _allocate_indexer_prefill_k(
            max_local_total_seq_lens, head_dim, device, fp8_dtype
        )
        from vllm_hcu.patch.worker.core_fix.patch_deepseek_v4_pcp import (
            current_pcp_batch, local_queries_enabled,
        )

        v4_pcp_batch = current_pcp_batch()
        local_queries = local_queries_enabled(v4_pcp_batch)
        for chunk in prefill_metadata.chunks:
            pcp_rows = None
            if v4_pcp_batch is not None:
                # DeepSeek V4 PCP: full KV, but only this rank's query rows.
                pcp_rows, local_rows = v4_pcp_batch.local_query_rows(
                    chunk.token_start, chunk.token_end,
                )
            local_cu_seq_lens = getattr(chunk, "local_cu_seq_lens", None)
            if local_cu_seq_lens is None:
                local_cu_seq_lens = chunk.cu_seq_lens
            local_total_seq_lens = getattr(
                chunk, "local_total_seq_lens", chunk.total_seq_lens
            )
            chunk_max_local_seq_lens = getattr(
                chunk,
                "max_local_total_seq_lens",
                chunk.total_seq_lens,
            )
            skip_kv_gather = getattr(chunk, "skip_kv_gather", False)
            k_fp8 = k_fp8_full[:chunk_max_local_seq_lens]
            k_scale = k_scale_full[:chunk_max_local_seq_lens]
            if not skip_kv_gather and local_total_seq_lens > 0:
                if not current_platform.is_rocm() or on_gfx938():
                    # C++ gather reads the token-major pages the C++ insert
                    # wrote; the Triton gather stays layout-parameterized
                    # for unit tests only.
                    ops.cp_gather_indexer_k_quant_cache(
                        hipc_kv_cache,
                        k_fp8,
                        k_scale,
                        chunk.block_table,
                        local_cu_seq_lens,
                    )
                else:
                    cp_gather_indexer_k_bf16_cache_triton(
                        kv_cache,
                        k_fp8,
                        chunk.block_table,
                        local_cu_seq_lens,
                    )
                    # cp_gather_indexer_k_quant_cache_triton(
                    #     kv_cache,
                    #     k_fp8,
                    #     k_scale,
                    #     chunk.block_table,
                    #     local_cu_seq_lens,
                    #     token_to_seq=chunk.token_to_seq,
                    # )

            # The first query subchunk initializes K/scale for all later
            # subchunks with skip_kv_gather=True, even if this PCP rank owns
            # no queries in that first subchunk.
            if pcp_rows is not None and pcp_rows.numel() == 0:
                continue

            topk_indices = topk_indices_buffer[
                chunk.token_start : chunk.token_end, :topk_tokens
            ]
            q_slice = q_fp8[chunk.token_start : chunk.token_end]
            weights_slice = weights[chunk.token_start : chunk.token_end]
            row_starts = chunk.cu_seqlen_ks
            row_ends = chunk.cu_seqlen_ke
            if pcp_rows is not None:
                # Local queries: Q and weights already hold only this rank's rows.
                q_rows, q_src, w_src = ((local_rows, q_fp8, weights) if local_queries
                                        else (pcp_rows, q_slice, weights_slice))
                q_slice = q_src.index_select(0, q_rows).contiguous()
                weights_slice = w_src.index_select(0, q_rows).contiguous()
                row_starts = row_starts.reshape(-1).index_select(0, pcp_rows)
                row_ends = row_ends.reshape(-1).index_select(0, pcp_rows)
                topk_indices = torch.empty(
                    (pcp_rows.numel(), topk_tokens), dtype=topk_indices.dtype,
                    device=topk_indices.device,
                )
            if local_total_seq_lens == 0:
                logits = q_slice.new_empty(
                    (q_slice.shape[0], 0), dtype=torch.float32
                )
                topk_indices.fill_(-1)
            else:
                logits = rocm_fp8_mqa_logits(
                    q_slice,
                    (k_fp8, k_scale.view(torch.float32)),
                    weights_slice,
                    row_starts,
                    row_ends,
                )
                if _use_lightop_sparse_mla_topk():
                    _lightop_topk_indices_prefill(
                        logits,
                        row_starts,
                        row_ends,
                        topk_indices,
                        topk_tokens,
                    )
                else:
                    topk_indices.copy_(
                        _topk_indices_torch(
                            logits,
                            topk_tokens,
                            row_starts,
                            row_ends,
                        )
                    )

            if pcp_rows is not None:
                topk_indices_buffer[
                    chunk.token_start : chunk.token_end, :topk_tokens
                ].index_copy_(0, pcp_rows, topk_indices)

            if dcp_world_size > 1:
                from vllm_hcu.model_executor.layers.sparse_attn_indexer import (
                    _merge_dcp_topk_global,
                )

                _merge_dcp_topk_global(
                    logits,
                    topk_indices,
                    topk_tokens,
                    dcp_rank,
                    dcp_world_size,
                    cp_kv_cache_interleave_size,
                    row_starts=chunk.cu_seqlen_ks,
                )
            # Do not retain the previous chunk's logits while allocating the
            # next one; the profiler reserves one bounded chunk at a time.
            del logits

    if has_decode:
        decode_metadata = layer_attn_metadata.decode
        assert decode_metadata is not None
        # kv_cache size requirement [num_block, block_size, n_head, head_dim],
        # we only have [num_block, block_size, head_dim],
        kv_cache = kv_cache.unsqueeze(-2)
        decode_lens = decode_metadata.decode_lens
        if decode_metadata.requires_padding:
            # pad in edge case where we have short chunked prefill length <
            # decode_threshold since we unstrictly split
            # prefill and decode by decode_threshold
            # (currently set to 1 + speculative tokens)
            padded_q_fp8_decode_tokens = pack_seq_triton(
                q_fp8[:num_decode_tokens], decode_lens
            )
        else:
            padded_q_fp8_decode_tokens = q_fp8[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_fp8.shape[1:]
            )
        # TODO: move and optimize below logic with triton kernels
        batch_size = padded_q_fp8_decode_tokens.shape[0]
        next_n = padded_q_fp8_decode_tokens.shape[1]
        assert batch_size == decode_metadata.seq_lens.shape[0]
        num_padded_tokens = batch_size * next_n
        use_lightop_sparse_mla_topk = _use_lightop_sparse_mla_topk()
        seq_lens = (
            decode_metadata.seq_lens[:batch_size]
            if use_lightop_sparse_mla_topk
            else decode_metadata.seq_lens
        )

        logits = rocm_fp8_paged_mqa_logits(
            padded_q_fp8_decode_tokens,
            kv_cache,
            weights[:num_padded_tokens],
            seq_lens,
            decode_metadata.block_table,
            decode_metadata.schedule_metadata,
            max_model_len=max_model_len,
            kcache_layout="normal" if normal_layout else "preshuffle",
        )

        # A padded decode batch has more kernel rows than actual decode
        # tokens.  Do not point those extra rows at the shared output buffer:
        # rows immediately after num_decode_tokens belong to prefill.
        topk_indices = get_decode_topk_output_buffer(
            topk_indices_buffer,
            num_padded_tokens,
            topk_tokens,
            decode_metadata.requires_padding,
        )

        if use_lightop_sparse_mla_topk:
            _lightop_topk_indices_decode(
                logits, seq_lens, next_n, topk_indices, topk_tokens
            )
        else:
            row_ends = _decode_row_ends_from_seq_lens(
                seq_lens, next_n, logits.shape[0]
            )
            topk_indices.copy_(
                _topk_indices_torch(
                    logits,
                    topk_tokens,
                    row_ends=row_ends,
                )
            )

        if dcp_world_size > 1:
            from vllm_hcu.model_executor.layers.sparse_attn_indexer import (
                _merge_dcp_topk_global,
            )

            _merge_dcp_topk_global(
                logits,
                topk_indices,
                topk_tokens,
                dcp_rank,
                dcp_world_size,
                cp_kv_cache_interleave_size,
            )

        if decode_metadata.requires_padding:
            # ``topk_indices`` is a disjoint scratch tensor in this case.
            # Unpack only the actual decode rows into the shared prefix so
            # the prefill suffix remains untouched.
            topk_indices = unpack_seq_triton(
                topk_indices.reshape(batch_size, -1, topk_indices.shape[-1]),
                decode_lens,
            )
            topk_indices_buffer[:num_decode_tokens, : topk_indices.shape[-1]] = (
                topk_indices
            )

    return topk_indices_buffer


def rocm_aiter_sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_fp8: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
) -> torch.Tensor:
    return rocm_aiter_sparse_attn_indexer_native(
        hidden_states,
        k_cache_prefix,
        kv_cache,
        q_fp8,
        k,
        weights,
        quant_block_size,
        scale_fmt,
        topk_tokens,
        head_dim,
        max_model_len,
        total_seq_lens,
        topk_indices_buffer,
        skip_k_cache_insert=False,
    )


def _decode_e8m0_scales(scale: torch.Tensor) -> torch.Tensor:
    if scale.dtype == torch.float8_e8m0fnu:
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            _upcast_e8m0_to_fp32,
        )

        return _upcast_e8m0_to_fp32(scale).contiguous()
    return scale.to(torch.float32)


def _expand_2d_block_scales(
    scale: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    scale = _decode_e8m0_scales(scale)
    row_blocks, col_blocks = scale.shape[-2:]
    row_block = math.ceil(rows / row_blocks)
    col_block = math.ceil(cols / col_blocks)
    scale = torch.repeat_interleave(scale, row_block, dim=-2)[..., :rows, :]
    scale = torch.repeat_interleave(scale, col_block, dim=-1)[..., :, :cols]
    return scale


def _apply_gptj_inv_rope_ref(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rope_dim: int,
) -> torch.Tensor:
    if rope_dim == 0 or x.numel() == 0:
        return x
    half_rot = rope_dim // 2
    nope_dim = x.shape[-1] - rope_dim
    dtype = x.dtype
    x = x.to(torch.float32)
    cache = cos_sin_cache.index_select(0, positions.to(torch.long))
    cos = cache[:, :half_rot].to(torch.float32)
    sin = cache[:, half_rot : 2 * half_rot].to(torch.float32)
    view_shape = (positions.shape[0],) + (1,) * (x.dim() - 2) + (half_rot,)
    cos = cos.view(view_shape)
    sin = sin.view(view_shape)
    rope = x[..., nope_dim:]
    y_even = rope[..., 0::2]
    y_odd = rope[..., 1::2]
    rope_out = torch.stack(
        (y_even * cos + y_odd * sin, y_odd * cos - y_even * sin),
        dim=-1,
    ).flatten(-2)
    x = x.clone()
    x[..., nope_dim:] = rope_out
    return x.to(dtype)


def _apply_inv_rope_ref(
    rotary_emb: torch.nn.Module,
    x: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
) -> torch.Tensor:
    if hasattr(rotary_emb, "forward_native"):
        try:
            query, _ = rotary_emb.forward_native(
                positions,
                x.clone(),
                None,
                inverse=True,
            )
            return query
        except TypeError:
            pass
    return _apply_gptj_inv_rope_ref(x, positions, rotary_emb.cos_sin_cache, rope_dim)


def rocm_inv_rope_einsum(
    rotary_emb: torch.nn.Module,
    o: torch.Tensor,
    positions: torch.Tensor,
    rope_head_dim: int,
    n_local_groups: int,
    o_lora_rank: int,
    wo_a: torch.nn.Module,
) -> torch.Tensor:
    """Reference inverse-RoPE + WO_A einsum path used on ROCm."""
    o_ref = _apply_inv_rope_ref(rotary_emb, o, positions, rope_head_dim).to(
        torch.bfloat16
    )
    o_ref = o_ref.view(o.shape[0], n_local_groups, -1)

    hidden_dim = o_ref.shape[-1]
    if hasattr(wo_a, "weight_scale_inv"):
        wo_a_weight = wo_a.weight.view(n_local_groups, o_lora_rank, hidden_dim).to(
            torch.float32
        )
        wo_a_scale = _expand_2d_block_scales(
            wo_a.weight_scale_inv.view(
                n_local_groups, -1, wo_a.weight_scale_inv.shape[-1]
            ),
            o_lora_rank,
            hidden_dim,
        )
        wo_a_weight = (wo_a_weight * wo_a_scale).to(torch.bfloat16)
    else:
        wo_a_weight = wo_a.weight.view(n_local_groups, o_lora_rank, hidden_dim).to(
            torch.bfloat16
        )

    return torch.einsum("tgd,grd->tgr", o_ref, wo_a_weight)


def rocm_ref_sparse_attn_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    scale: float,
    head_dim: int,
    attn_sink: torch.Tensor | None,
) -> torch.Tensor:
    indices = indices.clone().squeeze(1)
    s_q, h_q, d_qk = q.shape
    topk = indices.shape[-1]
    s_kv = kv.shape[0]
    if topk_length is not None:
        mask = torch.arange(topk, device=indices.device).unsqueeze(
            0
        ) >= topk_length.unsqueeze(1)
        indices[mask] = -1
    invalid_mask = (indices < 0) | (indices >= s_kv)
    indices[invalid_mask] = 0

    qf = q.float()
    gathered_kv = kv.index_select(0, indices.flatten()).reshape(s_q, topk, d_qk).float()
    scores = qf @ gathered_kv.transpose(1, 2)
    scores *= scale
    scores[invalid_mask.unsqueeze(1).expand_as(scores)] = float("-inf")

    orig_lse = torch.logsumexp(scores, dim=-1)
    lse_for_o = orig_lse
    if attn_sink is not None:
        lse_for_o = torch.logsumexp(
            torch.stack(
                [orig_lse, attn_sink[:h_q].view(1, h_q).expand_as(orig_lse)],
                dim=0,
            ),
            dim=0,
        )
    lse_for_o = lse_for_o.clone()
    lse_for_o[lse_for_o == float("-inf")] = float("+inf")
    probs = torch.exp(scores - lse_for_o.unsqueeze(-1))
    out = probs @ gathered_kv[..., :head_dim]
    lonely_q_mask = orig_lse == float("-inf")
    out[lonely_q_mask.unsqueeze(-1).expand_as(out)] = 0.0
    return out.to(torch.bfloat16)


def rocm_sparse_attn_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    scale: float,
    head_dim: int,
    attn_sink: torch.Tensor | None,
    output: torch.Tensor,
) -> None:
    output_chunk = rocm_ref_sparse_attn_prefill(
        q=q,
        kv=kv,
        indices=indices,
        topk_length=topk_length,
        scale=scale,
        head_dim=head_dim,
        attn_sink=attn_sink,
    )
    output.copy_(output_chunk.to(output.dtype))


def rocm_dequantize_blocked_k_cache(
    quant_k_cache: torch.Tensor,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
) -> torch.Tensor:
    fp8_dtype = current_platform.fp8_dtype()
    tile_size = 64
    num_tiles = nope_head_dim // tile_size

    num_blocks, block_size, _ = quant_k_cache.shape
    quant_k_cache = quant_k_cache.view(num_blocks, -1)
    input_nope_rope = quant_k_cache[
        :, : block_size * (nope_head_dim + 2 * rope_head_dim)
    ].view(num_blocks, block_size, nope_head_dim + 2 * rope_head_dim)
    input_nope = input_nope_rope[:, :, :nope_head_dim].view(fp8_dtype)
    input_rope = input_nope_rope[:, :, nope_head_dim:].view(torch.bfloat16)
    input_scale = (
        quant_k_cache[:, block_size * (nope_head_dim + 2 * rope_head_dim) :]
        .view(num_blocks, block_size, 8)[:, :, :num_tiles]
        .view(torch.float8_e8m0fnu)
    )

    result = torch.empty(
        (num_blocks, block_size, 1, head_dim),
        dtype=torch.bfloat16,
        device=quant_k_cache.device,
    )
    result[..., nope_head_dim:] = input_rope.unsqueeze(2)
    for tile_idx in range(num_tiles):
        cur_nope = input_nope[
            ..., tile_idx * tile_size : (tile_idx + 1) * tile_size
        ].to(torch.bfloat16)
        cur_scales = input_scale[:, :, tile_idx].to(torch.bfloat16).unsqueeze(-1)
        result[..., tile_idx * tile_size : (tile_idx + 1) * tile_size] = (
            cur_nope * cur_scales
        ).unsqueeze(2)
    return result


def rocm_ref_sparse_attn_decode(
    q: torch.Tensor,
    blocked_k: torch.Tensor,
    indices_in_kvcache: torch.Tensor,
    topk_length: torch.Tensor | None,
    scale: float,
    head_dim: int,
    attn_sink: torch.Tensor | None,
    extra_blocked_k: torch.Tensor | None = None,
    extra_indices_in_kvcache: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
) -> torch.Tensor:
    b, s_q, h_q, d_qk = q.shape

    def process_scope(
        cur_blocked_k: torch.Tensor,
        cur_indices: torch.Tensor,
        cur_topk_length: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cur_indices = cur_indices.reshape(b, s_q, -1)
        topk = cur_indices.size(-1)
        fixed_indices = torch.clamp_min(cur_indices, 0)
        gathered_kv = (
            cur_blocked_k.view(-1, d_qk)
            .index_select(0, fixed_indices.view(-1))
            .view(b, s_q, topk, d_qk)
        )
        invalid_mask = cur_indices == -1
        if cur_topk_length is not None:
            cur_topk_length = cur_topk_length.reshape(b)
            invalid_mask |= torch.arange(0, topk, device=invalid_mask.device).view(
                1, 1, topk
            ) >= cur_topk_length.view(b, 1, 1)
        return gathered_kv, invalid_mask

    gathered_kv, invalid_mask = process_scope(
        blocked_k, indices_in_kvcache, topk_length
    )
    if extra_blocked_k is not None:
        assert extra_indices_in_kvcache is not None
        gathered_kv1, invalid_mask1 = process_scope(
            extra_blocked_k, extra_indices_in_kvcache, extra_topk_length
        )
        gathered_kv = torch.cat([gathered_kv, gathered_kv1], dim=2)
        invalid_mask = torch.cat([invalid_mask, invalid_mask1], dim=2)

    gathered_kv = gathered_kv.view(b * s_q, -1, d_qk).float()
    gathered_kv[gathered_kv != gathered_kv] = 0.0
    qf = q.float().view(b * s_q, h_q, d_qk)
    attn_weight = qf @ gathered_kv.transpose(-1, -2)
    attn_weight *= scale
    attn_weight[
        invalid_mask.view(b * s_q, 1, -1).expand(b * s_q, h_q, invalid_mask.size(-1))
    ] = float("-inf")
    lse = attn_weight.logsumexp(dim=-1)
    attn_weight = torch.exp(attn_weight - lse.unsqueeze(-1))
    output = attn_weight @ gathered_kv[..., :head_dim]
    output = output.view(b, s_q, h_q, head_dim)
    lse = lse.view(b, s_q, h_q)

    if attn_sink is not None:
        output *= (1.0 / (1.0 + torch.exp(attn_sink.view(1, 1, h_q) - lse))).unsqueeze(
            -1
        )

    lonely_q_mask = lse == float("-inf")
    output[lonely_q_mask.unsqueeze(-1).expand_as(output)] = 0.0
    return output.squeeze(1).to(torch.bfloat16)


def rocm_forward_decode_fallback(
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    swa_k_cache: torch.Tensor,
    swa_only: bool,
    topk_indices: torch.Tensor | None,
    topk_lens: torch.Tensor | None,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    attn_sink: torch.Tensor | None,
    scale: float,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    output: torch.Tensor,
) -> None:
    blocked_swa = rocm_dequantize_blocked_k_cache(
        swa_k_cache,
        head_dim=head_dim,
        nope_head_dim=nope_head_dim,
        rope_head_dim=rope_head_dim,
    )
    blocked_extra = None
    if not swa_only:
        assert kv_cache is not None
        blocked_extra = rocm_dequantize_blocked_k_cache(
            kv_cache,
            head_dim=head_dim,
            nope_head_dim=nope_head_dim,
            rope_head_dim=rope_head_dim,
        )
    attn_out = rocm_ref_sparse_attn_decode(
        q=q.unsqueeze(1),
        blocked_k=blocked_swa,
        indices_in_kvcache=swa_indices.unsqueeze(1),
        topk_length=swa_lens,
        scale=scale,
        head_dim=head_dim,
        attn_sink=attn_sink[: q.shape[1]] if attn_sink is not None else None,
        extra_blocked_k=blocked_extra,
        extra_indices_in_kvcache=topk_indices,
        extra_topk_length=topk_lens,
    )
    output.copy_(attn_out.to(output.dtype))
