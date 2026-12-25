# SPDX-License-Identifier: Apache-2.0
"""Experimental GLM-5.4 DP decode via DTK DenseE4M3 and C4-style absorption."""
from functools import lru_cache

import flash_mla
import torch
import torch.nn.functional as F


class DensePage:
    """Single E4M3 encoding for dense MLA. Use the same scale for both banks."""

    def __init__(self, data, scale):
        if (data.dtype != torch.uint8 or data.ndim != 2 or data.size(1) != 576
                or not data.is_cuda or not data.is_contiguous() or not 0 < scale <= 1.e6):
            raise ValueError("expected contiguous [slots,576] storage and a calibrated scale")
        self.data = data
        self.scale = float(scale)
        self.descale = torch.tensor([self.scale], device=data.device, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def index_copy_(self, dim, idx, x):
        if dim != 0 or x.dtype != torch.bfloat16 or x.shape != (len(idx), 576):
            raise ValueError("invalid dense page update")
        values = x if self.scale == 1 else x.float()/self.scale
        # A calibration miss invalidates the experiment. Never silently clip.
        torch._assert_async(values.abs().amax() <= 448, "dense KV exceeds E4M3 range")
        self.data.index_copy_(0, idx, values.to(torch.float8_e4m3fn).view(torch.uint8))

    def index_select(self, dim, idx):
        v = self.data.index_select(dim, idx).view(torch.float8_e4m3fn)
        return (v.float()*self.descale).bfloat16()


def absorb(pair):
    # Equivalent layout to glm54_c4.absorb, without loading the PCP8 library.
    w, scale = pair
    if (w.shape != (64*448, 512) or w.dtype != torch.int8
            or scale.shape != (64*448, 1) or scale.dtype != torch.float32
            or not w.is_cuda or w.device != scale.device):
        raise ValueError("expected GLM channel INT8 KV projection")
    weights = (w.float()*scale).bfloat16().view(64, 448, 512)
    return weights[:, :192].contiguous(), weights[:, 192:].transpose(1, 2).contiguous()


def e4m3(x):
    # DenseE4M3 accepts one FP32 descale per tensor, not the nine scales
    # per row of a wire packet. Always convert from decoded values.
    x = x.float()
    scale = (x.abs().amax().clamp_min(1.e-12)/448).reshape(1)
    return (x/scale).clamp_(-448, 448).to(torch.float8_e4m3fn), scale


@lru_cache(maxsize=512)
def metadata(device, stream, length):
    # One DP request per rank per wave. Only immutable scheduling data is
    # reused. Never cache physical KV addresses across waves or migrations.
    blocks = (length+63)//64
    table = torch.arange(blocks, dtype=torch.int32, device=device)[None]
    lens = torch.full((1,), length, dtype=torch.int32, device=device)
    tile, splits = flash_mla.get_mla_decoding_metadata_dense_fp8(lens, 64, 1)
    return table, lens, tile, splits


def prepare(q, wk, page, rows, window=None, window_rows=None):
    if (q.shape != (1, 64, 256) or q.dtype != torch.bfloat16 or not q.is_cuda
            or rows.ndim != 1 or rows.dtype != torch.long or not 1 <= len(rows) <= 2048
            or q.device != rows.device or q.device != wk.device):
        raise ValueError("expected one GLM DP query and 1..2048 visible rows")
    # phase.attention has already rotated q and the last 64 columns of KV.
    latent = torch.bmm(q[:, :, :192].transpose(0, 1), wk).transpose(0, 1)
    query = torch.cat((latent, q[:, :, 192:]), -1)
    dense = isinstance(page, DensePage)
    if window is not None and (dense != isinstance(window, DensePage)
                               or (dense and page.scale != window.scale)):
        raise ValueError("window and main cache must have the same encoding and scale")
    def gather(bank, ids):
        return (bank.data if dense else bank).index_select(0, ids)
    kv = gather(page, rows)
    if window is not None:
        # The second bank has the same physical page mapping. Concatenate
        # before padding, so the two histories participate in one softmax.
        ids = rows[-128:] if window_rows is None else window_rows
        kv = torch.cat((kv, gather(window, ids)), 0)
    n = len(kv)
    table, lens, tile, splits = metadata(q.device, torch.cuda.current_stream().cuda_stream, n)
    q8, sq = e4m3(query.unsqueeze(1))
    padded = F.pad(kv, (0, 0, 0, -n % 64))
    if dense:
        k8, sk = padded.view(torch.float8_e4m3fn), page.descale
    else:
        k8, sk = e4m3(padded)
    return (q8, k8.view(-1, 64, 1, 576), table, lens, 512, tile, splits), sq, sk


def attend(args, sq, sk):
    out, _ = flash_mla.flash_mla_with_kvcache_fp8(
        *args, softmax_scale=1/16, causal=True, descale_q=sq, descale_k=sk)
    return out[:, 0]


def attention(q, packed, page, rows, window=None, window_rows=None):
    wk, wv = packed
    out = attend(*prepare(q, wk, page, rows, window, window_rows))
    return torch.bmm(out.transpose(0, 1), wv).reshape(1, 64*256)


@lru_cache(maxsize=256)
def verify_metadata(device, stream, length, window):
    # Eight independent causal prefixes of the same request. Reuse the main
    # blocks and give each query its own optional pair of SWA blocks first.
    blocks = (length+63)//64
    table = torch.arange(blocks, device=device, dtype=torch.int32).expand(8,-1)
    lens = torch.arange(length-7, length+1, device=device, dtype=torch.int32)
    if window:
        win = torch.arange(16,device=device,dtype=torch.int32).view(8,2)
        table = torch.cat((win,table+16),1)
        lens = lens+128
    tile, splits = flash_mla.get_mla_decoding_metadata_dense_fp8(lens,64,1)
    return table.contiguous(),lens,tile,splits


def verify8(q, packed, page, rows, window=None):
    """Verify anchor + seven draft tokens without reading later proposals."""
    wk,wv = packed
    n = len(rows)
    if q.shape != (8,64,256) or not isinstance(page,DensePage) or not 135 <= n <= 2048:
        raise ValueError("unexpected DFlash2 verification geometry")
    latent = torch.bmm(q[:,:,:192].transpose(0,1),wk).transpose(0,1)
    query = torch.cat((latent,q[:,:,192:]),-1)
    # Never derive an earlier row's FP8 scale from a future token.
    # The DTK ABI takes one scalar, so use a fixed scale in verification.
    torch._assert_async(query.abs().amax() <= 448, "verification Q outside E4M3")
    q8 = query[:,None].to(torch.float8_e4m3fn)
    sq = torch.ones(1, device=q.device)
    kv = F.pad(page.data.index_select(0,rows),(0,0,0,-n%64))
    if window is not None:
        if page.scale != window.scale:
            raise ValueError("incompatible dense window")
        ids = rows[-135:].unfold(0,128,1).reshape(-1)
        kv = torch.cat((window.data.index_select(0,ids),kv))
    table,lens,tile,splits = verify_metadata(q.device,torch.cuda.current_stream().cuda_stream,
                                            n,window is not None)
    args = (q8,kv.view(torch.float8_e4m3fn).view(-1,64,1,576),table,lens,512,tile,splits)
    out = attend(args,sq,page.descale)
    return torch.bmm(out.transpose(0,1),wv).transpose(0,1).reshape(8,-1)


@lru_cache(maxsize=128)
def batch_metadata(device, stream, batch, length):
    blocks = (length + 63) // 64
    table = torch.arange(batch * blocks, device=device, dtype=torch.int32).view(batch, blocks)
    lens = torch.full((batch,), length, device=device, dtype=torch.int32)
    tile, _ = flash_mla.get_mla_metadata()
    return table, lens, tile


def independent(q, packed, kv):
    """One independent query per sequence, even when there are eight rows."""
    b, n, d = kv.shape
    if (not 1 <= n <= 2176 or d != 576 or kv.dtype != torch.uint8
            or q.shape != (b, 64, 256) or q.dtype != torch.bfloat16):
        raise ValueError("invalid FP8 selected KV batch")
    wk, wv = packed
    latent = torch.bmm(q[:, :, :192].transpose(0, 1), wk).transpose(0, 1)
    query = torch.cat((latent, q[:, :, 192:]), -1)
    # The ABI accepts one scalar. Fixed scale prevents cross-request coupling.
    torch._assert_async(query.abs().amax() <= 448, "batched Q outside E4M3")
    q8 = query[:, None].to(torch.float8_e4m3fn)
    k8 = F.pad(kv, (0, 0, 0, -n % 64)).view(torch.float8_e4m3fn).view(-1, 64, 1, 576)
    table, lens, tile = batch_metadata(q.device, torch.cuda.current_stream().cuda_stream, b, n)
    # FP8 storage and gather, with BF16 accumulation inputs for long DSA.
    # Dense FP8 PV exceeded the error budget on low-variance logits.
    out, _ = flash_mla.flash_mla_with_kvcache(
        q=q8.bfloat16(), k_cache=k8.bfloat16(), block_table=table, cache_seqlens=lens,
        head_dim_v=512, tile_scheduler_metadata=tile, softmax_scale=1/16,
        causal=True, is_fp8_kvcache=False)
    return torch.bmm(out[:, 0].transpose(0, 1), wv).transpose(0, 1).reshape(b, -1)
