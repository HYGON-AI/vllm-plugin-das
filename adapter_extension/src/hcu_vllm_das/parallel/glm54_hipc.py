# SPDX-License-Identifier: Apache-2.0
"""GLM CT → signed HIPC producer, static Top8 routing, intranode EP8."""
import os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from . import glm54_ops as ops
from .glm54_placement import digest, physical, tables


# EP8, distinct Top8: at most one hit per source token per expert.
# The four masked buffers use 28 KiB per padded row, hence at most
# 32 * 2048 * 28 KiB = 1.75 GiB for a replica-free placement.
_MASKED_SEND_ROWS = 256
_MASKED_MAX_COUNT = 8 * _MASKED_SEND_ROWS


# The canonical physical-to-logical layout digest in the 08 manifest.
C4_08_MAP_HASH = "03d51718b8bd989f237efda4809db3b4ad1ae6b51cd5e5a05850b2fe71472495"


def c4_ep_schedule(layout, device, group, *, c4):
    """Resolve once per bound EP group. Per-step suffix checks still apply."""
    from hcu_adapter.infra.hcu_env import resolve

    mode, _ = resolve("GLM54_C4_EP_SCHEDULE", host="vllm")
    mode = "auto" if mode is None else mode
    if mode not in ("auto", "0", "1"):
        raise ValueError("GLM54_C4_EP_SCHEDULE must be auto, 0 or 1")
    if mode == "0":
        return False, "explicit_off"
    if not c4:
        return False, "non_c4"
    missing = None
    if torch.distributed.get_world_size(group) != 8 or len(layout[0]) != 264:
        missing = "ep8_264_slots_required"
    elif torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx938":
        missing = "gfx938_required"
    elif mode == "auto" and digest(layout) != C4_08_MAP_HASH:
        missing = "08_placement_required"
    else:
        from .glm54_c4 import library
        if not hasattr(library(), "glm54_select_route"):
            missing = "route_symbol_missing"
    if missing:
        if mode == "1":
            raise ValueError(f"GLM54_C4_EP_SCHEDULE=1 is incompatible: {missing}")
        return False, missing
    return True, "auto_08" if mode == "auto" else "explicit_on"


def prepack(packed):
    import deepgemm as dg
    def transform(w):
        if w.dtype != torch.uint8 or w.ndim != 3 or w.size(0) not in (32,33):
            raise ValueError("expected rank-local CT experts")
        b = w ^ 0x88
        return dg.pack_w4a8_moe_hipc_weight(((b<<4)|(b>>4)).view(torch.int8))
    w1,w2,s1,s2=packed
    return transform(w1),transform(w2),s1.float()/16,s2.float()/16


@triton.jit
def _pack8(X,S,Ids,Rows,Counts,A,AS,Capacity,E:tl.constexpr):
    i=tl.program_id(0)
    e=tl.load(Ids+i)
    if (e>=0)&(e<E):
        r=tl.atomic_add(Counts+e,1)
        tl.store(Rows+i,r)
        dst=e*Capacity+r
        c=tl.arange(0,8192)
        v=tl.load(X+(i//8)*6144+c,c<6144,0)
        tl.store(A+dst*6144+c,v,c<6144)
        tl.store(AS+dst,tl.load(S+i//8))


@triton.jit
def _merge8(Y,Ids,Rows,W,Out,Capacity,E:tl.constexpr):
    row=tl.program_id(0)
    cols=tl.program_id(1)*256+tl.arange(0,256)
    v=tl.full((256,),0.,tl.float32)
    for j in tl.static_range(8):
        i=row*8+j
        e=tl.load(Ids+i)
        active=(e>=0)&(e<E)
        r=tl.load(Rows+i,active,0)
        a=tl.load(Y+(e*Capacity+r)*6144+cols,active,0.).to(tl.float32)
        v+=a*tl.load(W+i,active,0.)
    tl.store(Out+row*6144+cols,v)


def ct_quant(x):
    # Preserve the checkpoint's BF16 step, two roundings and asymmetric range.
    return ops.quant(x.view(1,-1,6144),counts=x.new_full((1,),len(x),dtype=torch.int32))


def run_received(recv,idx,weights,counts,packed):
    import deepgemm as dg
    x,s=recv
    m,e=len(x),len(counts)
    if e not in (32,33) or idx.shape!=(m,8) or not idx.is_contiguous() or not weights.is_contiguous():
        raise ValueError("invalid local Top8 receipt")
    if e == 32 and (m > _MASKED_MAX_COUNT or max(counts) > _MASKED_MAX_COUNT):
        raise ValueError("256-slot receipt exceeds the EP8 dispatch limit")
    if not m:
        return x.new_empty((0,6144),dtype=torch.bfloat16)
    cap=max(128,triton.cdiv(max(counts),128)*128)
    a=x.new_empty((e,cap,6144))
    scale=s.new_empty((e,cap,1))
    live=x.new_zeros((e,),dtype=torch.int32)
    rows=torch.empty_like(idx,dtype=torch.int32)
    _pack8[(m*8,)](x,s,idx,rows,live,a,scale,cap,e)
    w1,w2,s1,s2=packed
    expected=max(1,triton.cdiv(sum(counts),e))
    def gemm(q,step,w,sc):
        y=q.new_empty((e,cap,w.size(1)),dtype=torch.bfloat16)
        dg.m_grouped_w4a8_gemm_nt_masked_hipc((q,step),(w,sc),y,live,expected)
        return y
    up=gemm(a,scale,w1,s1)
    aq,ar=ops.quant(up,swiglu=True,counts=live)
    down=gemm(aq,ar.unsqueeze(-1),w2,s2)
    out=down.new_empty((m,6144))
    _merge8[(m,24)](down,idx,rows,weights,out,cap,e,enable_fp_fusion=False)
    return out


class NormalEP:
    """One rank-private DeepEP buffer, one in-flight step on its caller stream."""
    def __init__(self,group,layout,device,project,*,c4=False):
        import deep_ep
        self.project=project
        self.ne=len(layout[0])
        self.rank = torch.distributed.get_rank(group)
        self.c4_schedule, reason = c4_ep_schedule(layout, device, group, c4=c4)
        if c4:
            print(f"GLM54_C4 EP policy rank={self.rank} active={int(self.c4_schedule)} "
                  f"reason={reason}", flush=True)
        self.maps={i+3:tables(row,device) for i,row in enumerate(layout)}
        compact=bool(os.getenv("GLM54_MLS_LIB")) and os.getenv("GLM54_MLS_COMPACT")=="1"
        channels=16 if compact else 64
        self.send=deep_ep.Config(channels,6,256,6,128)
        self.recv=deep_ep.Config(channels,4,256,6,128)
        if max(c.get_rdma_buffer_size_hint(12288,8) for c in (self.send,self.recv)):
            raise RuntimeError("GLM54 normal EP expects single-node communication")
        nvl=max(c.get_nvl_buffer_size_hint(12288,8) for c in (self.send,self.recv))
        self.buf=deep_ep.Buffer(group,nvl,0)
        self.shared=torch.cuda.Stream(device=device)
        self.wave_send=deep_ep.Config(16,6,256,6,128)
        self.wave_recv=deep_ep.Config(16,4,256,6,128)
        # The dispatch handle encodes channel count. Keep both configs paired.
        self.large_send=deep_ep.Config(12,6,256,6,128)
        self.large_recv=deep_ep.Config(12,4,256,6,128)
        self.mls=None
        if os.getenv("GLM54_MLS_LIB"):
            if not self.c4_schedule or self.ne!=264:
                raise ValueError("MLS requires C4 EP schedule and 33 slots per rank")
            from .glm54_mls import Mls
            self.mls=Mls(group,os.environ["GLM54_MLS_LIB"],compact=compact)
        self.tuned_08 = reason == "auto_08" or (self.c4_schedule and digest(layout) == C4_08_MAP_HASH)
        if self.tuned_08:
            self.small_recv = deep_ep.Config(16,2,256,6,128)
        self.small_layout=None
        self.seen_rows=set()
        self.logged=False

    def _wave_plan(self, rows):
        # A reference pass may disable the schedule on an existing 08 buffer.
        tuned = self.c4_schedule and self.tuned_08
        if rows == 2048:
            recv = self.small_recv if tuned else self.wave_recv
            return self.wave_send, recv, (1024, 1024), 16
        if rows == 6144 and tuned:
            # Start experts sooner without adding a fourth dispatch. Keep
            # the original token order and pair both 16-SM configurations.
            return self.wave_send, self.wave_recv, (1536, 2560, 2048), 16
        return self.large_send, self.large_recv, (2048,) * (rows // 2048), 12

    def __call__(self,h,layer,positions,real,*,aligned=False,suffix=None):
        # Both the aligned scatter and the suffix waves require 33 slots
        # per rank. A 256-slot map uses ordinary DeepEP even with C4 attention.
        if self.ne == 256:
            aligned = False
            suffix = None
        mark = suffix.mark if suffix is not None else None
        i=layer["layer_id"]
        def shared_mlp():
            return self.project(self.project(h,layer["gate_up"]),layer["down"],swiglu=True)
        if i<3:
            return shared_mlp()
        scores=F.linear(h.float(),layer["router"]).sigmoid()
        ids=(scores+layer["bias"]).topk(8,-1).indices
        weights=scores.gather(1,ids)
        weights*=2.5/weights.sum(1,keepdim=True).clamp_min(1.e-20)
        optimized=suffix is not None and self.c4_schedule
        if optimized:
            from .glm54_c4 import select_route
            if not aligned or self.ne!=264 or real!=len(h) or scores.shape!=(real,256):
                raise ValueError("expected full PCP8 suffix and 33 experts per rank")
            routes=select_route(ids,positions,self.maps[i],i,self.rank)
        else:
            routes=physical(ids,positions,i,self.maps[i]).contiguous()
        routes[real:]=-1
        weights[real:]=0
        if mark:
            mark("route")
        caller=torch.cuda.current_stream()
        shared=None
        def launch_shared():
            nonlocal shared
            self.shared.wait_stream(caller)
            with torch.cuda.stream(self.shared):
                shared=shared_mlp()
                h.record_stream(self.shared)
        if optimized and self.mls is not None:
            # The local conversion and the shared MLP are independent. Join
            # both before entering any peer wait in the persistent MLS grid.
            timed=self.mls.compact and getattr(suffix,"events",None) is not None
            if timed:
                start,ready,end=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
                start.record()
            if self.mls.compact:
                # Keep h and the shared output on their allocating stream.
                # record_stream would retain two 72 MiB allocations per
                # queued 6144-row layer until the device catches up.
                shared=shared_mlp()
                dst=self.mls.consume(layer["packed"],suffix)
                caller.wait_stream(self.shared)
            else:
                launch_shared()
                dst=self.mls.consume(layer["packed"],suffix)
                caller.wait_stream(self.shared)
                shared.record_stream(caller)
            if timed:
                ready.record()
            total=self.mls.run(h,routes,weights,dst)
            if timed:
                end.record()
                self.mls.samples.append((start,ready,end))
            mark("ep_waves")
            self.last_path = "mls"
            return total+shared
        if not optimized:
            launch_shared()
        if aligned:
            from .glm54_c4 import quant
            q,s=quant(h.contiguous(),ct_mode=True)
        else:
            q,s=ct_quant(h)
        if suffix is not None:
            from .glm54_c4 import SUFFIX_ROWS, waves
            if not aligned or len(q) not in SUFFIX_ROWS or real != len(q):
                raise ValueError("unexpected C4 EP wave shape")
            send, recv, sizes, sms = self._wave_plan(len(q))
            layout=after=None
            if optimized:
                if len(q)==2048:
                    if self.small_layout is None:
                        self.small_layout=[
                            (torch.empty(8,device=q.device,dtype=torch.int32),
                             torch.empty(self.ne,device=q.device,dtype=torch.int32),
                             torch.empty((size,8),device=q.device,dtype=torch.bool))
                            for size in sizes]
                    layout=self.small_layout
                    launch_shared()
                else:
                    after=launch_shared
                if len(q) not in self.seen_rows:
                    self.seen_rows.add(len(q))
                    label = str(sizes[0]) if len(set(sizes)) == 1 else "+".join(map(str, sizes))
                    print(f"GLM54_C4 EP rank={self.rank} rows={len(q)} tile={label} "
                          f"waves={len(sizes)} sms={sms} "
                          f"layout_out={layout is not None} affinity={after is not None}",flush=True)
            total = waves(self.shared,self.buf,send,recv,q,s,routes,
                          weights,self.ne,layer["packed"],sizes,suffix.scratch,suffix.replies,
                          layout=layout,after_experts=after)
        else:
            q, s = q.view(-1, 6144), s.view(-1, 1)
            if self.ne == 256 and len(h) > _MASKED_SEND_ROWS:
                # Padded source length is identical across ranks. Even ranks
                # with zero live tokens must participate in every round.
                total = torch.empty_like(h)
                for start in range(0, len(h), _MASKED_SEND_ROWS):
                    part = slice(start, start + _MASKED_SEND_ROWS)
                    total[part] = self._dispatch(q[part], s[part], routes[part],
                                                 weights[part], layer["packed"], False)
            else:
                total = self._dispatch(q, s, routes, weights, layer["packed"], aligned)
        caller.wait_stream(self.shared)
        shared.record_stream(caller)
        if mark:
            mark("ep_waves")
        self.last_path = "contiguous:128" if aligned else "masked:1"
        if not self.logged:
            self.logged=True
            print(f"GLM54 DeepEP normal CT INT8 → HIPC slots={self.ne} Top8 shared-stream",flush=True)
        if suffix is not None:
            return total + shared
        return (total.float()+shared.float()).bfloat16()

    def _dispatch(self, q, s, routes, weights, packed, aligned):
        # Release this round's receipt and handle before the next dispatch.
        nr, rd, ne, mask, _ = self.buf.get_dispatch_layout(routes, self.ne, async_finish=False)
        x, idx, rw, counts, handle, _ = self.buf.dispatch(
            (q, s), topk_idx=routes, topk_weights=weights,
            num_tokens_per_rank=nr, num_tokens_per_rdma_rank=rd, is_token_in_rank=mask,
            num_tokens_per_expert=ne, expert_alignment=128 if aligned else 1,
            config=self.send, async_finish=False)
        if aligned:
            from .glm54_c4 import experts
            local = experts(x, idx, rw, counts, packed)
        else:
            local = run_received(x, idx, rw, counts, packed)
        total, _, _ = self.buf.combine(local, handle, config=self.recv, async_finish=False)
        return total
