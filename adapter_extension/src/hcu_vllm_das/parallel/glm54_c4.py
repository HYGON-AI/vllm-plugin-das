# SPDX-License-Identifier: Apache-2.0
"""Opt-in PCP8 C4 suffix kernels. No model state or weights are mutated."""
import ctypes as ct
from functools import cache
import os
from pathlib import Path

import torch

from .glm54_profile import region, receipt, grouped

PREFIX = 131072
PART = 1024
# PCP8 partitions one to three complete 16K suffixes per scheduler step.
SUFFIX_ROWS = (2048, 4096, 6144)


_configured_library = None


def default_library_path():
    return Path("lib/glm54_c4.so").resolve()


def configure_library(path):
    """Bind the vLLM-configured artifact before loading kernels in this worker."""
    global _configured_library
    if not isinstance(path, str) or not path.strip():
        raise ValueError("glm54_prefill.c4_library must be a nonempty path")
    path = Path(path).resolve(strict=True)
    if path == _configured_library:
        return
    if _configured_library is not None or library.cache_info().currsize:
        raise RuntimeError("a worker cannot change its bound GLM54 C4 library")
    _configured_library = path


@cache
def library():
    legacy = os.environ.get("GLM54_C4_LIB")
    if _configured_library is not None:
        path, source = _configured_library, "additional_config"
    elif legacy:
        path, source = Path(legacy), "env"
    else:
        path, source = default_library_path(), "default"
    if (not path.is_absolute()
            or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938"):
        raise ValueError("expected absolute gfx938 kernel path")
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing GLM54 C4 library {path}. Run build_kernels.sh or supply "
            "--additional-config with glm54_prefill.c4_library."
        )
    lib = ct.CDLL(str(path))
    for name, ptr, sizes in (("pack", 3, 3), ("pg", 3, 1), ("rope", 5, 2),
                             ("glm54_join", 5, 1), ("gather8", 5, 1),
                             ("fill_rope", 4, 1), ("index_rope", 4, 2), ("split_kv", 4, 0),
                             ("wire", 2, 1), ("store_wire", 4, 1),
                             ("glm54_select2048", 4, 3), ("glm54_order2048", 1, 2),
                             ("glm54_select_route", 4, 4)):
        if name in ("glm54_select2048", "glm54_order2048", "glm54_select_route") and not hasattr(lib, name):
            continue  # Keep earlier C4 libraries usable with their original paths.
        fn = getattr(lib, name)
        fn.restype = ct.c_int
        fn.argtypes = [ct.c_void_p]*ptr + [ct.c_int]*sizes + [ct.c_void_p]
    print(f"GLM54_C4 LIB source={source} path={path.resolve()}", flush=True)
    return lib


def launch(name, tensors, *sizes):
    device = torch.cuda.current_device()
    if any(t is not None and (not t.is_cuda or not t.is_contiguous() or t.device.index != device)
           for t in tensors):
        raise ValueError(f"invalid device or strides for {name}")
    rc = getattr(library(), name)(*(t.data_ptr() if t is not None else None for t in tensors),
                                 *sizes, torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"GLM54 C4 {name} HIP status {rc}")


def quant(x, act=False, ct_mode=False):
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not 0 < x.numel() < 2**31:
        raise ValueError("invalid quantization source")
    k = x.size(1)//(1+int(act))
    y = x.new_empty((len(x), k), dtype=torch.int8)
    s = x.new_empty((len(x), 1), dtype=torch.float32)
    with region("pack",len(x),k,int(act),int(ct_mode)):
        launch("pack", (x, y, s), len(x), k, int(act)+2*int(ct_mode))
    return y, s


def dense(x, pair, swiglu=False):
    from lightop.minimax31_decode_lt import project
    from .glm54_lt import solution
    w, col = pair
    m, n, k = len(x), len(w), w.size(1)
    idx = solution(x.device, m, n, k)
    if idx is None or x.size(1) != k*(1+int(swiglu)):
        raise RuntimeError(f"no C4 LightOp plan for {(m,n,k)}")
    q, row = quant(x.contiguous(), swiglu)
    with region("dense",m,n,k):
        return project(None, w, col.flatten(), q, row.flatten(), idx).view(m, n)


def experts(recv, idx, weights, counts, packed, scratch=None, output=None):
    """Per-layer aligned count metadata from the current DeepEP receipt."""
    import deepgemm as dg
    from lightop import op
    x, s = recv
    m, n = len(x), sum(counts)
    if (len(counts) != 33 or any(c < 0 or c % 128 for c in counts)
            or n > m*8 + 33*127 or idx.shape != (m,8) or idx.dtype != torch.int64
            or weights.shape != idx.shape or weights.dtype != torch.float32):
        raise ValueError("invalid aligned GLM54 Top8 receipt")
    if output is not None and (output.shape != (m,6144) or output.dtype != torch.bfloat16
                               or output.device != x.device or not output.is_contiguous()):
        raise ValueError("bad expert output")
    if not n:
        return output.zero_() if output is not None else x.new_zeros((m,6144), dtype=torch.bfloat16)
    # Keep an extreme imbalance on one receiver from exhausting every rank.
    # Rows at the receiver are independent before combine. Eight routes per
    # token and at most 33*127 pad rows bound the scratch in each subcall.
    limit = 81920 if scratch is None else scratch.numel()//14336
    if limit < 4096*8 + 33*127:
        raise ValueError("HIPC arena too small")
    if n > limit:
        split = 8192 if scratch is None else 4096
        out = output if output is not None else x.new_empty((m,6144), dtype=torch.bfloat16)
        for first in range(0,m,split):
            sl = slice(first,first+split)
            local = idx[sl]
            actual = torch.bincount(local[local>=0],minlength=33).tolist()
            aligned = [(v+127)//128*128 for v in actual]
            out[sl] = experts((x[sl],s[sl]),local,weights[sl],aligned,packed,scratch)
        return out
    grouped(idx,counts)
    # The pinned allocator retains each source until the async copy completes.
    live = torch.tensor(counts, dtype=torch.int32, device="cpu", pin_memory=True).to(
        x.device, non_blocking=True)
    # One buffer serves score tiles and two sequential HIPC GEMMs. Up reads
    # [0,6144n) and writes [6144n,14336n). SwiGLU reuses the first 2048n
    # bytes, then down reads those and writes [2048n,14336n).
    if scratch is not None:
        if (scratch.dtype != torch.int8 or scratch.ndim != 1 or not scratch.is_contiguous()
                or scratch.device != x.device or scratch.data_ptr()%256):
            raise ValueError("invalid HIPC temporary storage")
        a = scratch[:n*6144].view(n,6144)
    else:
        a = x.new_empty((n,6144))
    scale = s.new_empty((n,1))
    mid = live.new_full((n,), -1)
    loc = live.new_full((m,8), -1)
    op.ep_scatter(x, s, idx, None, live, a, scale, mid, loc, 33, 128)
    w1,w2,s1,s2 = packed

    def gemm(q, w, cs):
        if scratch is None:
            out = x.new_empty((n,w.size(1)), dtype=torch.bfloat16)
        else:
            hi = n*14336
            out = scratch[hi-2*n*w.size(1):hi].view(torch.bfloat16).view(n,w.size(1))
        with region("hipc",n,w.size(1),q[0].size(1)):
            dg.m_grouped_w4a8_gemm_nt_contiguous_hipc(q, (w,cs), out, mid, config={"MODE":1006})
        return out
    up = gemm((a,scale), w1, s1)
    del a, scale
    if scratch is None:
        aq = quant(up, True, True)
    else:
        aq = scratch[:n*2048].view(n,2048), s.new_empty((n,1))
        with region("pack",n,2048,1,1):
            launch("pack",(up,*aq),n,2048,3)
    del up
    down = gemm(aq, w2, s2)
    del aq
    result = output if output is not None else down.new_empty((m,6144))
    with region("gather8",m,n):
        launch("gather8", (down,loc,idx,weights,result), m)
    return result


def select_route(ids, positions, table, layer, rank):
    # ids are the top-8 column indices of the unpadded 256-expert router.
    m = len(ids)
    if (m not in SUFFIX_ROWS or ids.shape != (m,8) or ids.dtype != torch.long
            or table.shape != (2,256) or table.dtype != torch.long or positions.shape != (m,)):
        raise ValueError("invalid C4 EP8 route shape")
    out = torch.empty_like(ids, memory_format=torch.contiguous_format)
    launch("glm54_select_route", (ids.contiguous(),positions.long().contiguous(),table,out),
           m,layer,rank,int(m>=4096))
    return out


def waves(stream, buf, send, recv, q, s, routes, weights, ne, packed, tile, scratch=None, replies=None,
          *, layout=None, after_experts=None):
    if isinstance(tile, int) and tile > 0:
        sizes = tuple(min(tile, len(q) - i) for i in range(0, len(q), tile))
    else:
        sizes = tile
    if (not isinstance(sizes, tuple) or not sizes or min(sizes) <= 0 or sum(sizes) != len(q)
            or (layout is not None and len(layout) != len(sizes))):
        raise ValueError("invalid C4 dispatch partition")
    caller = torch.cuda.current_stream()

    def dispatch(wave, first, size):
        sl = slice(first, first + size)
        key = routes[sl]
        if layout is None:
            nr,rd,nex,mask,_ = buf.get_dispatch_layout(key,ne)
        else:
            # A separate mask per wave stays live through its combine handle.
            nr,nex,mask = layout[wave]
            rd = None
            buf.get_dispatch_layout_out(key,ne,nr,rd,nex,mask)
        with region("dispatch",len(key)):
            result = buf.dispatch((q[sl],s[sl]),topk_idx=key,topk_weights=weights[sl],
                num_tokens_per_rank=nr,num_tokens_per_rdma_rank=rd,is_token_in_rank=mask,
                num_tokens_per_expert=nex,expert_alignment=128,config=send,async_finish=False)
        if os.getenv("GLM54_C4_TRACE"):
            receipt(result[1],result[3],mask,torch.distributed.get_rank())
        return result
    # All receipts stay alive while their compute is in flight. Record each
    # ready event separately to avoid waiting on unrelated, subsequent work.
    pending = []
    first = 0
    for wave, size in enumerate(sizes):
        x,idx,rw,counts,handle,_ = dispatch(wave, first, size)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            # A source sends at most one copy per token to this rank.
            if len(idx) > 8*size:
                raise RuntimeError("unexpected DeepEP receipt size")
            target = None if replies is None else replies[first*8:first*8+len(idx)]
            local = experts(x,idx,rw,counts,packed,scratch,target)
            pending.append((local,handle,stream.record_event(),x,idx,rw))
        first += size
    if after_experts is not None:
        # All receipt events precede shared work on the expert stream.
        # The caller can start combining without waiting for the shared MLP.
        after_experts()
    out = []
    for local,handle,ready,*_ in pending:
        caller.wait_event(ready)
        with region("combine",len(local)):
            y,_,_ = buf.combine(local,handle,config=recv,async_finish=False)
        local.record_stream(caller)
        out.append(y)
    return torch.cat(out)


def wire(x):
    if x.dtype != torch.bfloat16 or x.shape != (len(x),576) or len(x) not in SUFFIX_ROWS:
        raise ValueError("invalid suffix packet input")
    out = x.new_empty((len(x),612),dtype=torch.uint8)
    launch("wire",(x,out),len(x))
    return out


class Resident:
    """Each vLLM slot provides 640 bytes. Pack the first 612*N contiguously."""
    def __init__(self, slab):
        self.page = slab.view(torch.uint8).view(-1)[:len(slab)*612].view(-1,612)

    def commit_gathered(self, rows, x, restore):
        if (x.dtype != torch.uint8 or x.shape != (len(rows),612)
                or rows.shape != restore.shape or rows.ndim != 1
                or rows.dtype != torch.long or restore.dtype != torch.long):
            raise ValueError("invalid PCP restore indices")
        launch("store_wire",(x,restore,rows,self.page),len(rows))

    def commit(self, rows, x):
        self.page.index_copy_(0, rows, x)

    def read(self, rows):
        return self.page.index_select(0, rows)

    def prepare(self, rows):
        if rows.ndim != 1 or rows.dtype != torch.long or not 0 < len(rows) <= len(self.page):
            raise ValueError("invalid C4 KV address vector")
        out = self.page.new_empty((len(rows),1,576), dtype=torch.bfloat16)
        with region("pg",len(rows)):
            launch("pg", (self.page,rows,out), len(rows))
        return out


class Banks:
    def __init__(self, pages):
        library()
        from .glm54_c4_bmm import prepare_value_bmm

        self.layers = [Resident(page) for page in pages]
        self.value_bmm = prepare_value_bmm(self.layers[0].page.device)

    def tiles(self, slot, parts):
        return (self.layers[slot].read(rows) for rows in parts)


def absorb(pair):
    w, scale = pair
    if (w.shape != (64*448,512) or w.dtype != torch.int8
            or scale.shape != (64*448,1) or scale.dtype != torch.float32):
        raise ValueError("expected INT8 KV and one FP32 scale per output")
    wk = w.new_empty((64,192,512), dtype=torch.bfloat16)
    wv = w.new_empty((64,512,256), dtype=torch.bfloat16)
    launch("split_kv", (w,scale,wk,wv))
    return wk, wv


def index_features(x, cs):
    if (x.ndim != 3 or x.shape[1:] not in ((1,128),(32,128))
            or len(x) not in SUFFIX_ROWS or x.dtype != torch.bfloat16
            or any(t.numel() != len(x)*32 or t.dtype != x.dtype for t in cs)):
        raise ValueError("invalid C4 indexer shape")
    out = torch.empty_like(x)
    launch("index_rope", (x,*cs,out), len(x), x.shape[1])
    return out


def query(q, cs, wk, storage):
    cos, sin = cs
    if (q.shape[1:] != (64,256) or q.dtype != torch.bfloat16
            or any(t.numel() != len(q)*32 or t.dtype != q.dtype for t in cs)):
        raise ValueError("unexpected GLM54 RoPE geometry")
    out = storage.view(torch.bfloat16)[:len(q)*64*576].view(len(q),64,576)
    torch.bmm(q[...,:192].transpose(0,1),wk,out=out[...,:512].transpose(0,1))
    launch("fill_rope", (q,cos,sin,out), len(q))
    return out


def buffers(device):
    # Workspaces are rank-private, with caller-stream reads ordered after
    # combine. Both have room for the full 49152-row PCP restoration.
    return (torch.empty(1024*147456*4,device=device,dtype=torch.int8),
            torch.empty((49152,6144),device=device,dtype=torch.bfloat16))


def restore(states, order, group, workspace):
    import torch.distributed as dist
    pool, replies = workspace
    total = len(states)*8
    if (states.shape != (len(states),6144) or len(states) not in SUFFIX_ROWS or states.dtype != torch.bfloat16
            or order.shape != (total,) or order.dtype != torch.long):
        raise ValueError("invalid PCP sample restoration")
    tmp = pool.view(torch.bfloat16).view(-1,6144)[:total]
    out = replies[:total]
    gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
    gather(tmp,states.contiguous(),group=group)
    torch.index_select(tmp,0,order,out=out)
    return out


def _ordered_indices(ids, offset):
    # Keep the selected set, including the original LightOp tie resolution.
    # Stabilize the reduction order before sharing indices across layers.
    if hasattr(library(), "glm54_order2048"):
        launch("glm54_order2048", (ids,), len(ids), offset)
        return ids
    ordered = ids.sort(dim=1).values
    return torch.where(ordered >= PREFIX, ordered + offset, ordered) if offset else ordered


class Suffix:
    """Plan once per step, using real physical page vectors, not logical offsets."""
    def __init__(self, parts, rank, workspace=None):
        self.events = [] if os.environ.get("GLM54_C4_TIMING") == "1" else None
        self.mark("start")
        self.keys, main, windows = [], [], []
        self.parts = parts
        self.offsets = []
        current = PREFIX
        sliding = 0
        for i,(sl,read,win) in enumerate(parts):
            chunk = rank if i%2==0 else 15-rank
            if (sl.start != PART*i or sl.stop-sl.start != PART
                    or len(read) != PREFIX+(chunk+1)*PART or len(read)-win != PART+127):
                raise ValueError("unexpected PCP8 suffix segment")
            if not i:
                main.append(read[:PREFIX])
            if not i%2:
                self.keys.append(parts[i+1][1])
            self.offsets.append((current-PREFIX, sliding))
            windows.append(read[win:])
            sliding += PART+127
            if i%2:
                main.append(read[PREFIX:])
                current += len(read)-PREFIX
        self.main = torch.cat(main)
        self.scratch, self.replies = (workspace if workspace is not None else
                                      buffers(read.device) if read.is_cuda else (None,None))
        self.windows = torch.cat(windows)
        self.win_ids = (torch.arange(PART,device=read.device,dtype=torch.int32)[:,None]
                        + torch.arange(128,device=read.device,dtype=torch.int32))
        self.win_ids = torch.cat([self.win_ids+off for _,off in self.offsets])[:,None]

    def mark(self, name):
        if self.events is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.events.append((name,event))

    def report(self, rank, rows):
        if self.events is None:
            return
        import json
        self.mark("tail")
        self.events[-1][1].synchronize()
        totals = {}
        for (_,start),(name,end) in zip(self.events,self.events[1:]):
            totals[name] = totals.get(name,0.) + start.elapsed_time(end)
        print(f"GLM54_C4 TIMING rank={rank} rows={rows} " +
              json.dumps({k:round(v,3) for k,v in totals.items()}), flush=True)
        self.events = None

    def select(self, q, keys, w, pos):
        self.mark("index_features")
        from lightop.gemmopt import mqa_logits
        from lightop.fuse_topk_transform import topk_transform_ragged_v2
        result = {}
        end = (pos+1).int()
        start = torch.zeros_like(end)
        scaled = w*(128**-.5)
        radix = os.getenv("GLM54_C4_RADIX", "1") == "1" and hasattr(library(), "glm54_select2048")
        for i,(sl,read,_) in enumerate(self.parts):
            if i%2==0:
                k = keys.index_select(0,self.keys[i//2])
            buf = self.scratch[:PART*len(read)*4].view(torch.float32).view(PART,-1)
            with region("mqa",PART,len(read)):
                score = mqa_logits(q[sl].contiguous(),k[:len(read)],scaled[sl],start[sl],end[sl],
                               D_out=buf)
            ids = end.new_empty((PART,2048))
            with region("topk",PART,len(read)):
                if radix and score.dtype == torch.float32 and score.shape == (PART,len(read)):
                    flags = end.new_empty(PART)
                    launch("glm54_select2048", (score,end[sl],ids,flags), PART,len(read),1024)
                    # Resolve equal scores at the boundary with the original
                    # operator. Limit extra FP32 workspace for the common case.
                    tied = (flags == 0).nonzero().flatten()
                    if 0 < len(tied) <= 64:
                        fix = ids.new_empty((len(tied),2048))
                        topk_transform_ragged_v2(
                            score.index_select(0,tied),end[sl].index_select(0,tied),
                            out_offsets=start[:len(tied)],out_indices=fix)
                        ids.index_copy_(0,tied,fix)
                    elif len(tied) > 64:
                        topk_transform_ragged_v2(score,end[sl],out_offsets=start[sl],out_indices=ids)
                else:
                    topk_transform_ragged_v2(score,end[sl],out_offsets=start[sl],out_indices=ids)
            del score
            offset = self.offsets[i][0]
            result[sl.start] = _ordered_indices(ids, offset)
        self.mark("mqa_topk")
        return result

    def attention(self, q, banks, slot, selected, packed, cs):
        from flash_mla import cuda as native
        wk, wv = packed
        aq = query(q, cs, wk, self.scratch)
        self.mark("absorb_q")
        ids = torch.cat([selected[sl.start] for sl,_,_ in self.parts])[:,None]
        def attend(bank, rows, index):
            kv = banks.layers[bank].prepare(rows)
            self.mark("kv_unpack")
            with region("dsa",len(aq),len(kv),index.size(-1)):
                return native.sparse_prefill_fwd(aq,kv,index,1/16,512,None,None,None,None,None,None,None)
        second = 54 <= slot < 82
        result,_,lm = attend(slot-28 if second else slot,self.main,ids)
        self.mark("dsa")
        if second:
            b,_,lw = attend(slot,self.windows,self.win_ids)
            # Both attention kernels have finished reading Q on the current stream.
            out = self.scratch.view(torch.bfloat16)[:result.numel()].view_as(result)
            launch("glm54_join",(result,b,lm.contiguous(),lw.contiguous(),out),lm.numel())
            result = out
            del b
            self.mark("window_join")
        y = torch.empty_like(q)
        from .glm54_c4_bmm import project_value
        # Older adapters supply a layers-only bank without kernel preparation.
        project_value(result, wv, y, enabled=getattr(banks, "value_bmm", False))
        self.mark("value")
        return y.view(len(q),-1)
